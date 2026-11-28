"""Paired Phase 1/2/3 one-core benchmark; baseline is loaded read-only from Git."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','RAYON_NUM_THREADS'):os.environ[key]='1'
import argparse,csv,json,platform,subprocess,sys,types
from pathlib import Path
from time import perf_counter
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import psutil
from audio_pipeline import AudioPipeline,PipelineConfig
from audio_pipeline.ingestion import read_wav,float_to_pcm,pcm_to_float,write_wav
from audio_pipeline.resampling import resample
from audio_pipeline.denoisers.rnnoise import RNNoiseDenoiser
from evaluation.latency import measure_causal_latency,distribution
from evaluation.audio_metrics import reference_metrics,audio_stats

BASELINE='0f7ca635688934eb97bcedd70787f1019e6ebfc7'


def baseline_module(path,package):
    source=subprocess.check_output(['git','show',BASELINE+':'+path],cwd=ROOT,text=True,encoding='utf-8')
    module=types.ModuleType(package+'._phase1_'+Path(path).stem)
    module.__package__=package;module.__file__=str(ROOT/path)
    exec(compile(source,module.__file__,'exec'),module.__dict__)
    return module


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',default='samples/development_noisy.wav')
    parser.add_argument('--reference',default='samples/development_clean.wav')
    parser.add_argument('--repeats',type=int,default=3)
    args=parser.parse_args();os.chdir(ROOT)
    x=read_wav(args.input).samples;reference=read_wav(args.reference).samples
    if not 1<=args.repeats<=3 or not 0<len(x)<=40000:raise ValueError('Short workloads only: <=5 seconds, 1..3 repeats')
    old_resampler=baseline_module('audio_pipeline/resampling.py','audio_pipeline')
    old_engine=baseline_module('audio_pipeline/denoisers/rnnoise.py','audio_pipeline.denoisers')
    old_stream=baseline_module('audio_pipeline/streaming.py','audio_pipeline')
    old_pipeline=baseline_module('audio_pipeline/pipeline.py','audio_pipeline')
    old_stream.StreamingResampler=old_resampler.StreamingResampler
    native=RNNoiseDenoiser();native_path=str(native.path);native.close()
    legacy_session=lambda cfg:old_stream.StreamingSession(cfg,factory=lambda _:old_engine.RNNoiseDenoiser(native_path))
    old_pipeline.StreamingSession=legacy_session
    cfg=PipelineConfig(model='rnnoise',fail_safe=False,max_chunk_samples=80)
    global BASELINE
    BASELINE='1652dadbcd4a0c9ccf9d6a00f7eed2bff3c4341d'
    p2_resampler=baseline_module('audio_pipeline/resampling.py','audio_pipeline')
    p2_engine=baseline_module('audio_pipeline/denoisers/rnnoise.py','audio_pipeline.denoisers')
    p2_stream=baseline_module('audio_pipeline/streaming.py','audio_pipeline')
    p2_pipeline=baseline_module('audio_pipeline/pipeline.py','audio_pipeline')
    p2_stream.StreamingResampler=p2_resampler.StreamingResampler
    p2_session=lambda cfg:p2_stream.StreamingSession(cfg,factory=lambda _:p2_engine.RNNoiseDenoiser(native_path))
    p2_pipeline.StreamingSession=p2_session
    pipelines={'phase1':old_pipeline.AudioPipeline(cfg),'phase2':p2_pipeline.AudioPipeline(cfg),'phase3':AudioPipeline(cfg)}
    duration=len(x)/8000;raw=float_to_pcm(x)
    proc=psutil.Process();affinity=proc.cpu_affinity();proc.cpu_affinity([min(affinity)])
    results={name:{'file_seconds':[],'stream_seconds':[],'frame_ms':[],'rss_samples':[]} for name in pipelines}
    try:
        for pipeline in pipelines.values():pipeline.process_array(x)
        for repeat in range(args.repeats):
            order=list(pipelines)
            if repeat%2:order.reverse()
            for name in order:
                pipeline=pipelines[name];record=results[name]
                start=perf_counter();result=pipeline.process_array(x);record['file_seconds'].append(perf_counter()-start)
                with pipeline.create_session() as session:
                    out=[];start=perf_counter()
                    for i in range(0,len(raw),160):out.append(session.process(raw[i:i+160]))
                    out.append(session.flush());record['stream_seconds'].append(perf_counter()-start)
                    record['frame_ms'].extend(session.frame_timings)
                    assert sum(map(len,out))==len(raw)
                record['rss_samples'].append(proc.memory_info().rss)
                record['quality']={**reference_metrics(reference,result.audio),**audio_stats(result.audio)}
                record['last_output']=result.audio
        for name,record in results.items():
            record['file_throughput_x']=duration/float(np.mean(record['file_seconds']))
            record['file_rtf']=float(np.mean(record['file_seconds']))/duration
            record['sustained_stream_throughput_x']=duration/float(np.mean(record['stream_seconds']))
            record['sustained_stream_rtf']=float(np.mean(record['stream_seconds']))/duration
            record['native_frame_in_stream']=distribution(record.pop('frame_ms'))
            factory=legacy_session if name=='phase1' else p2_session if name=='phase2' else None
            record['causal']=[measure_causal_latency(x,cfg,c,session_factory=factory) for c in (2.5,5,10,20)]
        # One short actual paced run is separate from controlled arrival replay.
        realtime=measure_causal_latency(x,cfg,10,realtime=True)
        model_only={}
        native_x=resample(x,8000,48000);native_x=np.pad(native_x,(0,(-len(native_x))%480)).reshape(-1,480)
        for name,cls in [('phase1',lambda:old_engine.RNNoiseDenoiser(native_path)),('phase2',lambda:p2_engine.RNNoiseDenoiser(native_path)),('phase3',RNNoiseDenoiser)]:
            model=cls()
            try:
                for frame in native_x:model.process_frame(frame)
                model.reset();times=[]
                for frame in native_x:
                    start=perf_counter();model.process_frame(frame);times.append((perf_counter()-start)*1000)
                model_only[name]=distribution(times)
            finally:model.close()
        delta=results['phase3']['last_output']-results['phase2']['last_output']
        for record in results.values():record.pop('last_output')
        verified=proc.cpu_affinity()==[min(affinity)]
        report={'baseline_refs':{'phase1':'0f7ca635688934eb97bcedd70787f1019e6ebfc7','phase2':BASELINE},'input':args.input,'duration_seconds':duration,'input_samples':len(x),'repeats':args.repeats,
                'environment':{'os':platform.platform(),'python':platform.python_version(),'processor':platform.processor(),
                    'affinity':proc.cpu_affinity(),'affinity_verified':verified,'threads':{k:os.environ.get(k) for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','RAYON_NUM_THREADS')}},
                'settings':{'wet':cfg.wet,'gain_db':cfg.gain_db,'highpass_hz':cfg.highpass_hz,'native_binary':Path(native_path).name},
                'results':results,'model_only_service_ms':model_only,'realtime_paced_phase3':realtime,
                'phase3_vs_phase2_file_speedup':results['phase3']['file_throughput_x']/results['phase2']['file_throughput_x'],
                'phase3_vs_phase2_stream_speedup':results['phase3']['sustained_stream_throughput_x']/results['phase2']['sustained_stream_throughput_x'],
                'max_output_difference':float(np.max(np.abs(delta))),
                'throughput_target':'Achieved' if verified and min(results['phase3']['file_throughput_x'],results['phase3']['sustained_stream_throughput_x'])>=5 else 'Not achieved' if verified else 'Pending verification',
                'method':'Same verified native binary and actual original Git source, same input/settings/core/threads. One warmup each, alternating order. Initialization included for file, excluded for stream/model-only. Scheduling replay and actual paced run are distinct. Finite workload; environmental variation and no hard latency guarantee.'}
    finally:proc.cpu_affinity(affinity)
    dest=ROOT/'reports/final';dest.mkdir(exist_ok=True)
    (dest/'paired_benchmark.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    with (dest/'paired_causal_events.csv').open('w',newline='',encoding='utf-8') as out:
        fields=['implementation','chunk_ms',*results['phase1']['causal'][0]['events'][0]]
        writer=csv.DictWriter(out,fieldnames=fields);writer.writeheader()
        for name,result in results.items():
            for causal in result['causal']:
                writer.writerows({'implementation':name,'chunk_ms':causal['chunk_ms'],**event} for event in causal['events'])
    print(json.dumps({'throughput_target':report['throughput_target'],
                     'phase3_file_x':results['phase3']['file_throughput_x'],
                     'phase3_stream_x':results['phase3']['sustained_stream_throughput_x'],
                     'controlled_max_ms':[(r['chunk_ms'],r['latency_from_sample_capture']['max_ms']) for r in results['phase3']['causal']],
                     'paced_max_ms':realtime['latency_from_sample_capture']['max_ms'],
                     'max_output_difference_vs_phase2':report['max_output_difference']},indent=2))


if __name__=='__main__':main()
