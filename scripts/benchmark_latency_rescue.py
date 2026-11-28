"""Short one-core real-neural comparison. Preserves raw causal events and every repeat."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','RAYON_NUM_THREADS'):os.environ[key]='1'
import argparse,csv,gc,json,platform,sys,threading,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,psutil
from audio_pipeline import AudioPipeline,PipelineConfig
from audio_pipeline.streaming import StreamingSession
from audio_pipeline.ingestion import read_wav,float_to_pcm,pcm_to_float
from audio_pipeline.denoisers.rnnoise import RNNoiseDenoiser
from evaluation.neural_candidates import DPDFNet8k,CallV4
from evaluation.audio_metrics import reference_metrics,audio_stats
from evaluation.latency import measure_causal_latency,distribution


class ComparisonPipeline(AudioPipeline):
    def __init__(self,config,factory):super().__init__(config);self.factory=factory
    def create_session(self):return StreamingSession(self.config,factory=self.factory)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models',nargs='+',choices=['rnnoise','dpdfnet_8k','call_v4','rnnoise_legacy'],default=['rnnoise','dpdfnet_8k','call_v4'])
    parser.add_argument('--asset-dir',default='work/latency-rescue/assets')
    parser.add_argument('--repeats',type=int,choices=[1,2,3],default=3)
    parser.add_argument('--paced-repeats',type=int,choices=[1,2,3],default=3)
    parser.add_argument('--output-dir',default='reports/latency_rescue')
    args=parser.parse_args();assets=(ROOT/args.asset_dir).resolve();dest=(ROOT/args.output_dir).resolve();dest.mkdir(parents=True,exist_ok=True)
    x=read_wav(ROOT/'samples/development_noisy.wav').samples;clean=read_wav(ROOT/'samples/development_clean.wav').samples
    assert 0<len(x)<=40000 and x.shape==clean.shape
    factories={'rnnoise':lambda _:RNNoiseDenoiser(),'dpdfnet_8k':lambda _:DPDFNet8k(assets/'dpdfnet2_8khz.onnx'),'call_v4':lambda _:CallV4(assets/'call_denoiser_v4.onnx')}
    if 'rnnoise_legacy' in args.models:
        from audio_pipeline.denoisers.rnnoise_legacy import LegacyRNNoiseDenoiser
        factories['rnnoise_legacy']=lambda _:LegacyRNNoiseDenoiser()
    process=psutil.Process();old=process.cpu_affinity();process.cpu_affinity([min(old)])
    try:
        for name in args.models:
            factory=factories[name];cfg=PipelineConfig(model='rnnoise' if name=='rnnoise' else 'onnx',fail_safe=False,max_chunk_samples=80)
            pipe=ComparisonPipeline(cfg,factory);dur=len(x)/8000;raw=float_to_pcm(x)
            rss=[];stop=threading.Event()
            def sample_memory():
                while not stop.wait(.01):rss.append(process.memory_info().rss)
            sampler=threading.Thread(target=sample_memory,daemon=True);sampler.start()
            try:
                probe=factory(cfg)
                try:
                    assert probe.neural
                    model_info=probe.get_metadata()
                finally:probe.close()
                pipe.process_array(x) # one warmup, not a hidden repeated model search
                file_seconds=[];stream_seconds=[];frame_ms=[]
                for _ in range(args.repeats):
                    start=time.perf_counter_ns();result=pipe.process_array(x);file_seconds.append((time.perf_counter_ns()-start)/1e9)
                    assert not result.metadata['fallback'] and result.metadata['model']['neural'] and len(result.audio)==len(x)
                    with pipe.create_session() as session:
                        output=[];start=time.perf_counter_ns()
                        for i in range(0,len(raw),160):output.append(session.process(raw[i:i+160]))
                        output.append(session.flush());stream_seconds.append((time.perf_counter_ns()-start)/1e9);frame_ms.extend(session.frame_timings)
                        assert sum(map(len,output))==len(raw) and not session.get_metadata()['fallback']
                controlled=[];paced=[]
                for chunk in (2.5,5,10,20):
                    for repeat in range(args.repeats):
                        r=measure_causal_latency(x,cfg,chunk,factory=factory);r['repeat']=repeat+1;controlled.append(r)
                    for repeat in range(args.paced_repeats):
                        r=measure_causal_latency(x,cfg,chunk,realtime=True,factory=factory);r['repeat']=repeat+1;paced.append(r)
                # Same normal/quiet fixtures and settings for every engine; no official data or ASR.
                quality=[]
                for condition,signal in [('clean',clean),('noisy',x),('noise_only',x-clean)]:
                    for gain in (1.,.1):
                        result=pipe.process_array(signal*gain);y=result.audio;active=np.abs(clean)>.01
                        quality.append({'condition':condition,'input_gain':gain,'metrics':reference_metrics(clean*gain,y) if condition!='noise_only' else None,
                                        'active_rms_change_db':float(20*np.log10(np.sqrt(np.mean(y[active]**2))/np.sqrt(np.mean((clean*gain)[active]**2)))) if condition!='noise_only' else None,
                                        'rms_noise_suppression_db':float(20*np.log10(np.sqrt(np.mean((signal*gain)**2))/max(np.sqrt(np.mean(y*y)),1e-12))) if condition=='noise_only' else None,
                                        'output_stats':audio_stats(y),'fallback':result.metadata['fallback'],'exact_sample_count':len(y)==len(signal)})
                # Model-adapter-only service, init excluded, one native warmup and measured pass.
                from audio_pipeline.resampling import resample
                engine=factory(cfg)
                try:
                    native=resample(x,8000,engine.sample_rate);native=np.pad(native,(0,(-len(native))%engine.frame_size)).reshape(-1,engine.frame_size)
                    for frame in native:engine.process_frame(frame)
                    engine.reset();model_times=[]
                    for frame in native:
                        start=time.perf_counter_ns();engine.process_frame(frame);model_times.append((time.perf_counter_ns()-start)/1e6)
                    split_timing=engine.get_metadata()
                finally:engine.close()
                primary_c=[r for r in controlled if r['chunk_ms']==10];primary_p=[r for r in paced if r['chunk_ms']==10]
                maximum_c=max(r['latency_from_sample_capture']['max_ms'] for r in primary_c)
                maximum_p=max(r['latency_from_sample_capture']['max_ms'] for r in primary_p)
                verified=all(r['alignment']['verified'] and r['session']['model']['neural'] and not r['session']['fallback'] for r in controlled+paced)
                report={'engine':name,'model':model_info,'duration_seconds':dur,'input_samples':len(x),'file_seconds':file_seconds,'stream_seconds':stream_seconds,
                        'file_throughput_x':dur/float(np.mean(file_seconds)),'stream_throughput_x':dur/float(np.mean(stream_seconds)),
                        'file_rtf':float(np.mean(file_seconds))/dur,'stream_rtf':float(np.mean(stream_seconds))/dur,
                        'model_adapter_only_ms':distribution(model_times),'model_adapter_split_timing':split_timing,'frame_in_stream_ms':distribution(frame_ms),
                        'controlled':controlled,'paced':paced,'quality':quality,'primary_10ms':{'controlled_max_ms':maximum_c,'paced_max_ms':maximum_p,
                         'all_actual_neural_alignment_verified':verified,'strict_30ms_timing_achieved':verified and maximum_c<30 and maximum_p<30},
                        'environment':{'platform':platform.platform(),'python':platform.python_version(),'affinity':process.cpu_affinity(),'one_logical_core_verified':process.cpu_affinity()==[min(old)],
                         'gc_enabled':gc.isenabled(),'perf_counter':vars(time.get_clock_info('perf_counter')),'thread_limits':{k:os.environ[k] for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','RAYON_NUM_THREADS')}},
                        'sampled_peak_rss_bytes':max(rss+[process.memory_info().rss]),'rss_sampling_interval_seconds':.01,
                        'scope':'Finite public English digits with synthetic noise; no multilingual/WER/official acceptance. All repeat maxima retained. Model selection also requires quality/rights; timing alone does not grant selection.',
                        'settings':{'wet':cfg.wet,'highpass_hz':cfg.highpass_hz,'gain_db':cfg.gain_db},
                        'method':'Same pipeline and fixtures; one warmup; file includes model initialization, stream/model-only excludes it. CPU-only, actual models; controlled and paced remain distinct. No busy wait, GC disabling or global timer changes.'}
            finally:stop.set();sampler.join(timeout=2)
            (dest/(name+'_benchmark.json')).write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
            with (dest/(name+'_events.csv')).open('w',newline='',encoding='utf-8') as out:
                fields=['mode','chunk_ms','repeat',*controlled[0]['events'][0]];writer=csv.DictWriter(out,fieldnames=fields);writer.writeheader()
                for mode,runs in [('controlled',controlled),('paced',paced)]:
                    for run in runs:writer.writerows({'mode':mode,'chunk_ms':run['chunk_ms'],'repeat':run['repeat'],**e} for e in run['events'])
            print(json.dumps({'engine':name,'file_x':report['file_throughput_x'],'stream_x':report['stream_throughput_x'],'primary_10ms':report['primary_10ms'],'sampled_rss':report['sampled_peak_rss_bytes']}),flush=True)
    finally:process.cpu_affinity(old)


if __name__=='__main__':main()
