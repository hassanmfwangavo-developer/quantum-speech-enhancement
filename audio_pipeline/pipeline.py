from dataclasses import asdict,dataclass,replace
from pathlib import Path
from time import perf_counter
import numpy as np
from .config import PipelineConfig
from .exceptions import ModelUnavailable
from .ingestion import read_wav,validate_array,pcm_to_float,float_to_pcm,write_wav
from .resampling import resample
from .preprocessing import Preprocessor
from .streaming import StreamingSession


@dataclass
class EnhancementResult:
    audio: np.ndarray
    metadata: dict
    def to_dict(self): return self.metadata.copy()


class AudioPipeline:
    def __init__(self,config=None): self.config=config or PipelineConfig()
    def create_session(self):
        if self.config.model=='deepfilter_ft_v1_experimental':
            raise ModelUnavailable('This supplier profile is file-only; use deepfilter_ft_v1_streaming in the isolated CPU runtime for incremental PCM')
        return StreamingSession(self.config)

    def process_array(self,samples,sample_rate=8000,*,control=None):
        if control: control.check()
        start=perf_counter(); audio=validate_array(samples,sample_rate,self.config)
        x=resample(audio.samples,sample_rate,8000)
        if self.config.model in ('deepfilter','deepfilter_ft_v1_experimental'):
            if self.config.model=='deepfilter':
                from .denoisers.deepfilter import DeepFilterFile
                model=DeepFilterFile(self.config.model_path)
            else:
                from .denoisers.supplier_file import SupplierFile
                model=SupplierFile()
            dry=Preprocessor(self.config).process(x); fallback=False; warnings=[]
            begin=perf_counter()
            try:
                if self.config.model=='deepfilter':wet=resample(model.process_audio(resample(dry,8000,48000),control=control),48000,8000)[:len(x)]
                else:wet=model.process_audio(dry,control=control)
            except ModelUnavailable as exc:
                if not self.config.fail_safe: raise
                wet=dry; fallback=True; warnings.append(f"DeepFilterNet passthrough fallback: {exc}")
            inference=perf_counter()-begin
            y=np.clip(self.config.wet*wet+(1-self.config.wet)*dry,-1,32767/32768)
            info={"model":model.get_metadata(),"fallback":fallback,"warnings":warnings,"inference_seconds":inference,
                  "latency":{"status":"file subprocess time includes launch, model load, resampling and I/O; streaming unavailable",
                             "worst_case_added_ms_excluding_compute":None}}
        else:
            with self.create_session() as session:
                pcm=float_to_pcm(x); size=self.config.max_chunk_samples*2
                chunks=[]
                for i in range(0,len(pcm),size):
                    if control: control.check()
                    chunks.append(session.process(pcm[i:i+size]))
                chunks.append(session.flush()); y=pcm_to_float(b''.join(chunks)); info=session.get_metadata()
        if control: control.check()
        seconds=perf_counter()-start; duration=len(x)/8000
        info.update({"status":"fallback" if info['fallback'] else "ok","input_sample_rate":sample_rate,"output_sample_rate":8000,
                     "input_samples":len(audio.samples),"output_samples":len(y),"duration_seconds":duration,
                     "processing_seconds":seconds,"real_time_factor":seconds/duration,"throughput_x":duration/max(seconds,1e-12),
                     "output_channels":1,"output_bit_depth":16,"output_path":None,
                     "warnings":audio.warnings+info['warnings'],"timing_status":"measured wall clock; initialization included"})
        return EnhancementResult(y.astype(np.float32),info)

    def process_pcm(self,pcm):
        if len(pcm)>self.config.max_bytes: from .exceptions import AudioError; raise AudioError("PCM size exceeds limit")
        return self.process_array(pcm_to_float(pcm))

    def process_file(self,input_path,output_path):
        audio=read_wav(input_path,self.config)
        result=self.process_array(audio.samples,audio.sample_rate)
        result.metadata['warnings']=list(dict.fromkeys(audio.warnings+result.metadata['warnings']))
        write_wav(output_path,result.audio); result.metadata['output_path']=str(Path(output_path).resolve())
        return result


def clean_audio(input_path,output_path,model="auto",**options):
    return AudioPipeline(PipelineConfig(model=model,**options)).process_file(input_path,output_path)
