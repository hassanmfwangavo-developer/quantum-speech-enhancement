"""Paired uninstrumented full-stream comparisons against immutable commit 8a050c1."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','RAYON_NUM_THREADS'):os.environ[key]='1'
import argparse,hashlib,json,platform,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,psutil,torch
from audio_pipeline import PipelineConfig
from audio_pipeline.streaming import StreamingSession
from audio_pipeline.ingestion import read_wav,float_to_pcm
from evaluation.latency import measure_causal_latency,distribution
from scripts.profile_streaming_cpu import engine_module,BASE


def stream_run(cfg,factory,pcm,process):
    initialized=time.perf_counter()
    with StreamingSession(cfg,factory=factory) as session:
        init=time.perf_counter()-initialized;chunks=[];calls=[];rss_before=process.memory_info().rss
        began=time.perf_counter()
        for i in range(0,len(pcm),160):
            start=time.perf_counter_ns();value=session.process(pcm[i:i+160]);calls.append((time.perf_counter_ns()-start)/1e6)
            chunks.append(value)
        start=time.perf_counter();chunks.append(session.flush());flush=time.perf_counter()-start
        elapsed=time.perf_counter()-began
        info=session.get_metadata();rss_after=process.memory_info().rss
    output=b''.join(chunks);assert len(output)==len(pcm) and not info['fallback']
    return {'initialization_seconds':init,'full_stream_seconds':elapsed,'full_stream_throughput_x':len(pcm)/16000/elapsed,
        'full_stream_rtf':elapsed/(len(pcm)/16000),'call_service':distribution(calls),'flush_seconds':flush,
        'rss_before_bytes':rss_before,'rss_after_bytes':rss_after,'metadata':info,'output_sha256':hashlib.sha256(output).hexdigest()},output


def stability(cfg,factory,process,seconds):
    chunk=float_to_pcm(np.random.default_rng(992).normal(0,.02,80).astype(np.float32));output=hashlib.sha256();samples=0;snapshots=[]
    with StreamingSession(cfg,factory=factory) as session:
        began=time.perf_counter()
        for i in range(seconds*100):
            y=session.process(chunk);samples+=len(y)//2;output.update(y)
            if i in (99,999,2999,seconds*100-1):
                snapshots.append({'input_frames':i+1,'rss_bytes':process.memory_info().rss,'state':session.engine.state_summary(),
                    'partial_native_samples':len(session.native),'timing_history_samples':len(session.frame_timings)})
        y=session.flush();samples+=len(y)//2;output.update(y);elapsed=time.perf_counter()-began
        meta=session.get_metadata()
    assert samples==seconds*8000 and not meta['fallback']
    return {'input_seconds':seconds,'output_samples':samples,'processing_seconds_excluding_load':elapsed,
        'full_stream_throughput_x':seconds/elapsed,'output_sha256':output.hexdigest(),'snapshots':snapshots,'metadata':meta,
        'scope':'Actual neural stream, fixed synthetic 10 ms PCM chunk repeated; no audio accumulation/replay, ASR or speech-quality claim. Timing includes flush, loop and bounded diagnostic samples.'}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--label',required=True);parser.add_argument('--screen',action='store_true')
    parser.add_argument('--model-directory',help='Explicit compatible bundle, identical in both paired implementations; never changes its configuration')
    parser.add_argument('--candidate-source',help='Optional trusted frozen source snapshot for reproducing rejected trials; default uses the selected implementation')
    parser.add_argument('--fixture-repetitions',type=int,default=1,help='Repeat the public fixture within one continuous stream; screen mode only when longer than five seconds')
    parser.add_argument('--buffers-only-baseline',action='store_true',help='Ablation: compare identical new buffers with original grouped-convolution math versus the new batched-matrix kernel')
    parser.add_argument('--original-buffers-baseline',action='store_true',help='Ablation: use the new matrix kernel in both versions, comparing original versus reused buffers')
    args=parser.parse_args()
    if args.buffers_only_baseline and args.original_buffers_baseline:parser.error('Choose one ablation at a time')
    if not 1<=args.fixture_repetitions<=8:parser.error('Use 1..8 bounded fixture repetitions')
    if args.fixture_repetitions>1 and not args.screen:parser.error('Longer fixtures use --screen; causal timing remains bounded to the original short fixture')
    if not args.label.replace('_','').isalnum():parser.error('Use a short alphanumeric label')
    if (ROOT/'reports/streaming_cpu_pass'/(args.label+'_paired.json')).exists():parser.error('Preserve the existing measurements; choose a new label')
    process=psutil.Process();original=process.cpu_affinity();core=min(original);process.cpu_affinity([core]);torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    modules={'before':engine_module(BASE),'after':engine_module(source_file=args.candidate_source)}
    if args.buffers_only_baseline:
        original_module=modules['before'];modules['before']=engine_module(isolated=True,source_file=args.candidate_source)
        modules['before'].GroupedFrameConv.forward=original_module.GroupedFrameConv.forward
    elif args.original_buffers_baseline:
        modules['before'].GroupedFrameConv.forward=modules['after'].GroupedFrameConv.forward
    factories={name:(lambda config,module=module:module.DeepFilterStreamingDenoiser(args.model_directory)) for name,module in modules.items()}
    cfg=PipelineConfig(model='deepfilter_ft_v1_streaming',max_chunk_samples=80,fail_safe=False)
    x=np.tile(read_wav(ROOT/'samples/development_noisy.wav').samples,args.fixture_repetitions);pcm=float_to_pcm(x)
    report={'label':args.label,'date':'2026-12-04','baseline_commit':BASE,
        'baseline_kind':('New buffer path with original grouped-convolution kernel (ablation)' if args.buffers_only_baseline else
            'Original buffers/state handling with candidate matrix kernel (ablation)' if args.original_buffers_baseline else 'Unmodified 8a050c1 implementation'),
        'comparison':'Same process, model checkpoint, configuration, 10 ms chunks, PCM, CPU affinity, thread counts and harness; alternating pair order',
        'environment':{'python':platform.python_version(),'torch':torch.__version__,'cuda':torch.version.cuda,'cpu_affinity':[core],'threads':1,
            'platform':platform.platform(),'thread_env':{key:os.environ[key] for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','RAYON_NUM_THREADS')}},
        'input':{'path':'samples/development_noisy.wav','fixture_repetitions':args.fixture_repetitions,
            'sha256_pcm':hashlib.sha256(pcm).hexdigest(),'samples':len(x),'seconds':len(x)/8000},
        'full_stream_pairs':[],'causal_pairs':[],'stability':{},'no_checkpoint_or_lookahead_changes':True}
    try:
        # Warm each complete path before the comparisons. Initialization is
        # separately measured, never included in sustained-stream throughput.
        for name in factories:stream_run(cfg,factories[name],pcm,process)
        for repeat in range(3):
            order=['before','after'] if repeat%2==0 else ['after','before'];rows={};outputs={}
            for name in order:rows[name],outputs[name]=stream_run(cfg,factories[name],pcm,process)
            delta=np.frombuffer(outputs['before'],'<i2').astype(np.int32)-np.frombuffer(outputs['after'],'<i2').astype(np.int32)
            report['full_stream_pairs'].append({'repeat':repeat+1,'order':order,'versions':rows,
                'speedup':rows['before']['full_stream_seconds']/rows['after']['full_stream_seconds'],
                'pcm_max_abs_difference':int(np.max(abs(delta))),'pcm_changed_samples':int(np.count_nonzero(delta))})
        if not args.screen:
            for realtime in (False,True):
                for repeat in range(3):
                    order=['before','after'] if repeat%2==0 else ['after','before'];versions={}
                    for name in order:
                        versions[name]=measure_causal_latency(x,cfg,10,realtime=realtime,session_factory=lambda config,name=name:StreamingSession(config,factory=factories[name]))
                    report['causal_pairs'].append({'repeat':repeat+1,'paced':realtime,'order':order,'versions':versions})
            for name in factories:report['stability'][name]=stability(cfg,factories[name],process,60)
        summary={}
        for name in factories:
            seconds=[r['versions'][name]['full_stream_seconds'] for r in report['full_stream_pairs']]
            summary[name]={'full_stream_throughput_x':len(x)/8000/float(np.mean(seconds)),
                'full_stream_seconds_mean':float(np.mean(seconds)),
                'all_full_stream_repeats_x':[r['versions'][name]['full_stream_throughput_x'] for r in report['full_stream_pairs']]}
        summary['paired_speedup_geomean']=float(np.exp(np.mean(np.log([r['speedup'] for r in report['full_stream_pairs']]))))
        report['summary']=summary;out=ROOT/'reports/streaming_cpu_pass';out.mkdir(exist_ok=True)
        source=Path(args.candidate_source) if args.candidate_source else ROOT/'audio_pipeline/denoisers/deepfilter_stream.py'
        report['candidate_source_sha256']=hashlib.sha256(source.read_bytes()).hexdigest()
        report['affinity_verified']=process.cpu_affinity()==[core]
        (out/(args.label+'_paired.json')).write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
        print(json.dumps({'label':args.label,'summary':summary,'pcm_differences':[r['pcm_max_abs_difference'] for r in report['full_stream_pairs']],
            'latency':[{ 'repeat':r['repeat'],'paced':r['paced'],'maxima_ms':{name:v['latency_from_sample_capture']['max_ms'] for name,v in r['versions'].items()}} for r in report['causal_pairs']]},indent=2))
    finally:process.cpu_affinity(original)


if __name__=='__main__':main()
