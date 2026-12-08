"""One stateful session per caller. A session is synchronous, not thread safe."""
from time import perf_counter
from collections import deque
from math import sqrt
import numpy as np
from .config import PipelineConfig
from .denoisers import create_denoiser
from .denoisers.dsp_fallback import Passthrough
from .exceptions import AudioError,ModelUnavailable,SessionClosed
from .ingestion import pcm_to_float,float_to_pcm
from .preprocessing import Preprocessor
from .resampling import StreamingResampler


class StreamingSession:
    def __init__(self,config=None,factory=None):
        self.config=config or PipelineConfig()
        self.factory=factory or create_denoiser
        self.reset()

    def reset(self):
        if hasattr(self,'engine'): self.engine.close()
        self.warnings=deque(maxlen=16); self.fallback=False
        try:
            self.engine=self.factory(self.config)
        except ModelUnavailable as exc:
            # DeepFilterNet must never quietly pretend to be a streaming engine.
            if not self.config.fail_safe or self.config.model in ('deepfilter','deepfilter_ft_v1_streaming','deepfilter_runb'): raise
            self.engine=Passthrough(); self.fallback=True
            self.warnings.append(f"NEURAL UNAVAILABLE: explicit passthrough fallback: {exc}"[:500])
        self.pre=Preprocessor(self.config)
        self.up=StreamingResampler(8000,self.engine.sample_rate)
        self.down=StreamingResampler(self.engine.sample_rate,8000)
        delay=(self.up.delay_seconds+self.down.delay_seconds)*8000+self.engine.delay_samples*8000/self.engine.sample_rate
        if abs(delay-round(delay))>1e-6: raise AudioError("Total fixed delay must align to telephone samples")
        self.alignment_samples=round(delay)
        self.to_discard=self.alignment_samples
        self.native=np.empty(0,np.float32)
        self.dry_history=np.zeros(self.engine.delay_samples,np.float32)
        self.dry_position=0
        self.last_wet_gain=1.0; self.transition_position=0; self.transition_length=0
        self.received=0; self.emitted=0; self.closed=False
        self.frame_count=0; self.inference_seconds=0.; self.frame_timings=deque(maxlen=self.config.timing_history_size)
        self.inference_frame_count=0
        self.resampling_seconds=0.; self.processing_seconds=0.
        return self

    def _run(self,x):
        start=perf_counter(); incoming=self.up.process(x)
        native=np.concatenate((self.native,incoming)) if len(self.native) else incoming
        self.resampling_seconds+=perf_counter()-start
        outputs=[]; size=self.engine.frame_size; consumed=0
        while len(native)-consumed>=size:
            frame=native[consumed:consumed+size]; consumed+=size
            # Delay the dry path by exactly the engine's waveform delay.
            delay=len(self.dry_history)
            if not delay:
                dry=frame
            elif delay>=size and delay%size==0:
                position=self.dry_position
                dry=self.dry_history[position:position+size].copy()
                self.dry_history[position:position+size]=frame
                self.dry_position=(position+size)%delay
            else:
                joined=np.concatenate((self.dry_history,frame))
                dry=joined[:size].copy(); self.dry_history[:]=joined[size:]
            start=perf_counter()
            engine_elapsed=0.
            if self.fallback:
                wet=dry
            else:
                try:
                    try:wet=self.engine.process_frame(frame)
                    finally:
                        engine_elapsed=perf_counter()-start
                        self.inference_frame_count+=1
                    if wet.shape!=frame.shape or not np.isfinite(wet).all():
                        raise AudioError("Denoiser returned invalid samples")
                except Exception as exc:
                    if not self.config.fail_safe:
                        self.close(); raise
                    self.fallback=True; self.warnings.append(f"Runtime passthrough fallback: {type(exc).__name__}: {exc}"[:500])
                    self.transition_length=round(self.config.fallback_transition_ms*self.engine.sample_rate/1000) if self.frame_count else 0
                    self.transition_position=0
                    wet=dry
            if self.fallback and self.transition_position<self.transition_length:
                progress=np.minimum(1.,(np.arange(size)+self.transition_position+1)/self.transition_length)
                wet=dry*(self.last_wet_gain+(1-self.last_wet_gain)*progress)
                self.transition_position+=size
            elif not self.fallback:
                dry_energy=float(dry@dry)
                self.last_wet_gain=min(1.,max(.05,sqrt(max(0.,float(wet@wet))/dry_energy))) if dry_energy>1e-12 else 1.
            self.inference_seconds+=engine_elapsed; self.frame_count+=1
            # Bounded diagnostic history, not one item for every lifetime frame.
            self.frame_timings.append(engine_elapsed*1000)
            mix=self.config.wet*wet+(1-self.config.wet)*dry
            start=perf_counter(); y=self.down.process(mix); self.resampling_seconds+=perf_counter()-start
            if self.to_discard:
                skip=min(self.to_discard,len(y)); y=y[skip:]; self.to_discard-=skip
            outputs.append(np.clip(y,-1,32767/32768))
        self.native=native[consumed:].copy()
        return np.concatenate(outputs) if outputs else np.empty(0,np.float32)

    def process(self,pcm_chunk: bytes) -> bytes:
        if self.closed: raise SessionClosed("Session is flushed/closed; call reset()")
        if not isinstance(pcm_chunk,bytes): raise AudioError("Streaming requires little-endian int16 PCM bytes")
        if len(pcm_chunk)%2: raise AudioError("Chunk splits an int16 sample")
        n=len(pcm_chunk)//2
        if n>self.config.max_chunk_samples: raise AudioError("Streaming chunk exceeds configured limit")
        if self.config.stream_max_seconds is not None and self.received+n>int(self.config.stream_max_seconds*8000):
            raise AudioError("Session exceeds explicit streaming lifetime policy")
        if not n: return b''
        start=perf_counter(); x=pcm_to_float(pcm_chunk)
        self.received+=n; y=self._run(self.pre.process(x)); self.emitted+=len(y)
        out=float_to_pcm(y)
        self.processing_seconds+=perf_counter()-start
        return out

    def flush(self) -> bytes:
        if self.closed: return b''
        if not self.received:
            self.close(); return b''
        start=perf_counter()
        # Drain FIRs and model overlap/lookahead, padding only once at EOS.
        begin_flush=getattr(self.engine,'begin_flush',None)
        if begin_flush is not None:
            upstream_tail=(len(self.up.taps)-1+self.up.down-1)//self.up.down
            begin_flush(len(self.native)+upstream_tail)
        frame_phone=int(np.ceil(self.engine.frame_size*8000/self.engine.sample_rate))
        y=self._run(self.pre.process(np.zeros(self.alignment_samples+2*frame_phone,np.float32)))
        needed=self.received-self.emitted
        if len(y)<needed:
            self.close(); raise AudioError("Insufficient drained audio; invalid model delay contract")
        y=y[:needed]; self.emitted+=len(y)
        out=float_to_pcm(y)
        self.close()
        self.processing_seconds+=perf_counter()-start
        return out

    def get_metadata(self):
        model=self.engine.get_metadata(); frame_ms=1000*self.engine.frame_size/self.engine.sample_rate
        fixed_ms=self.alignment_samples/8
        return {"model":model,"input_samples":self.received,"output_samples":self.emitted,
                "fallback":self.fallback,"warnings":list(self.warnings),"frames":self.frame_count,
                "stream_lifetime_limit_seconds":self.config.stream_max_seconds,
                "timing_history_samples":len(self.frame_timings),"warning_history_samples":len(self.warnings),
                "output_kind":"passthrough fallback (not enhanced)" if self.fallback else "processed",
                "processing_seconds":self.processing_seconds,"inference_seconds":self.inference_seconds,
                "resampling_seconds":self.resampling_seconds,"inference_ms_per_frame":1000*self.inference_seconds/max(1,self.inference_frame_count),
                "inference_timing_status":"Measured denoiser process_frame adapter call, including its conversions; excludes passthrough fallback and postprocessing",
                "other_processing_seconds":max(0.,self.processing_seconds-self.inference_seconds-self.resampling_seconds),
                "latency":{"frame_accumulation_max_ms":frame_ms,"model_delay_ms":model['algorithmic_delay_ms'],
                  "resampler_group_delay_ms":1000*(self.up.delay_seconds+self.down.delay_seconds),
                  "fixed_signal_delay_ms":fixed_ms,"worst_case_added_ms_excluding_compute":fixed_ms+frame_ms,
                  "legacy_bound_assumption":"Fixed signal delay + one frame interval, assuming frame-aligned input chunks; caller batching and scheduling excluded",
                  "arbitrary_chunk_bound_ms_excluding_compute":fixed_ms+frame_ms+self.config.max_chunk_samples/8,
                  "hard_worst_case_guaranteed":False,
                  "status":"Derived signal/frame components; actual caller batching and output availability require timestamped measurement",
                  "caller_chunk_duration_ms_max":self.config.max_chunk_samples/8},
                "buffered_native_samples":len(self.native),"alignment_removed_samples":self.alignment_samples}

    def close(self):
        self.closed=True; self.engine.close()
        self.native=np.empty(0,np.float32); self.dry_history=np.empty(0,np.float32)

    def __enter__(self): return self
    def __exit__(self,*args): self.close()
