import csv,json,os,platform
from pathlib import Path
from time import perf_counter
import numpy as np
from audio_pipeline import AudioPipeline,PipelineConfig
from audio_pipeline.ingestion import float_to_pcm
from .latency import measure_causal_latency


def benchmark(samples,model='rnnoise',repeats=2,output_prefix=None,*,control=None):
    if not 1<=repeats<=3 or not 0<len(samples)<=40000:
        raise ValueError("Controlled benchmark: 1..3 repeats and <=5 seconds")
    import psutil
    proc=psutil.Process(); original=None; affinity_verified=False; core=None
    try:
        original=proc.cpu_affinity(); core=min(original); proc.cpu_affinity([core]); affinity_verified=proc.cpu_affinity()==[core]
    except (AttributeError,psutil.Error): pass
    cfg=PipelineConfig(model=model,fail_safe=False,max_chunk_samples=80)
    pipeline=AudioPipeline(cfg); timings=[]; file_timings=[]; frames=[]; memory=[]; infos=[]; resampling=[]; stream_seconds=[]
    try:
        pipeline.process_array(samples,control=control)  # warmup excluded
        cpu_before=proc.cpu_times(); start_total=perf_counter()
        for _ in range(repeats):
            if control:control.check()
            start=perf_counter(); result=pipeline.process_array(samples,control=control); file_timings.append(perf_counter()-start)
            with pipeline.create_session() as session:
                pcm=float_to_pcm(samples)
                stream_start=perf_counter()
                for i in range(0,len(pcm),160):
                    if control:control.check()
                    start=perf_counter(); session.process(pcm[i:i+160]); timings.append((perf_counter()-start)*1000)
                session.flush(); stream_seconds.append(perf_counter()-stream_start)
                infos.append(session.get_metadata()); frames.extend(session.frame_timings)
                resampling.append(session.resampling_seconds)
            memory.append(proc.memory_info().rss)
        wall=perf_counter()-start_total; cpu_after=proc.cpu_times()
        cpu_percent=100*((cpu_after.user+cpu_after.system)-(cpu_before.user+cpu_before.system))/wall
        causal=measure_causal_latency(samples,cfg,10,control=control)
    finally:
        if original is not None: proc.cpu_affinity(original)
    duration=len(samples)/8000; latency=infos[-1]['latency']
    percentiles={key:float(np.percentile(timings,p)) for key,p in [('median_ms',50),('p95_ms',95),('p99_ms',99)]}
    fixed=latency['worst_case_added_ms_excluding_compute']
    report={"model":model,"model_metadata":infos[-1]['model'],"audio_duration_seconds":duration,"repeats":repeats,
      "environment":{"platform":platform.platform(),"python":platform.python_version(),"processor":platform.processor(),"logical_cpus":os.cpu_count(),
      "affinity_verified":affinity_verified,"core":core,"thread_env":{k:os.environ.get(k) for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','RAYON_NUM_THREADS']}},
      "file_processing_seconds_mean":float(np.mean(file_timings)),"real_time_factor":float(np.mean(file_timings)/duration),
      "throughput_x":float(duration/np.mean(file_timings)),"stream_call":{"mean_ms":float(np.mean(timings)),"min_ms":min(timings),"max_ms":max(timings),**percentiles},
      "sustained_stream_throughput_x":float(duration/np.mean(stream_seconds)),
      "sustained_stream_rtf":float(np.mean(stream_seconds)/duration),
      "inference_frame_ms_mean":float(np.mean(frames)),"resampling_seconds_mean":float(np.mean(resampling)),
      "latency_components":latency,"added_latency_bound_with_p95_compute_ms":fixed+percentiles['p95_ms'],
      "latency_target":causal['latency_target'],
      "latency_criterion":causal['criterion'],
      "causal_latency":{k:v for k,v in causal.items() if k not in ('events','session')},
      "estimate_status":"Fixed signal delay + maximum frame accumulation + measured P95 call compute; empirical estimate, not a hard worst-case bound",
      "throughput_target":"Achieved" if affinity_verified and duration/np.mean(file_timings)>=5 else "Not achieved" if affinity_verified else "Pending verification",
      "sampled_rss_peak_bytes":max(memory),"rss_note":"max sampled process RSS, not OS high-water mark; includes imports", "cpu_process_percent":cpu_percent,
      "method":"Warmup excluded; one-core affinity verified when supported; 10ms PCM calls. File initialization, sustained streaming and native frame inference reported separately. Controlled sample/chunk arrival timestamps plus measured serialized service time establish causal output availability; empirical maximum is not a hard guarantee. No device/network/load scheduling validation."}
    if output_prefix:
        p=Path(output_prefix); p.parent.mkdir(parents=True,exist_ok=True)
        p.with_suffix('.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        with p.with_suffix('.csv').open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=['call_index','processing_ms']); writer.writeheader()
            writer.writerows({'call_index':i,'processing_ms':v} for i,v in enumerate(timings))
        with p.with_name(p.stem+'_causal.csv').open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=list(causal['events'][0])); writer.writeheader(); writer.writerows(causal['events'])
        observed=causal['latency_from_sample_capture']
        p.with_suffix('.md').write_text(f"# CPU benchmark: {model}\n\nDuration: {duration:.3f} s. File throughput: {report['throughput_x']:.2f}x; RTF {report['real_time_factor']:.4f}. Sustained stream throughput: {report['sustained_stream_throughput_x']:.2f}x.\n\nStreaming call P95: {percentiles['p95_ms']:.3f} ms. Fixed signal delay plus maximum frame accumulation: {fixed:.2f} ms before compute. Estimate with P95 compute: {report['added_latency_bound_with_p95_compute_ms']:.3f} ms; this is not a hard bound.\n\nObserved controlled-arrival live output maximum: {observed['max_ms'] if observed else 'unavailable'} ms. Criterion: {causal['criterion']}. Target classification: {report['latency_target']}, for this finite run only. Correlation verification: {causal['alignment']['verified']}.\n\n{report['method']}\n",encoding='utf-8')
    return report
