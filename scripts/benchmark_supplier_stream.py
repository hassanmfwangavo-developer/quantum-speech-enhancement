"""Finite one-core measurements of the genuine stateful ft_v1 path."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','RAYON_NUM_THREADS'):os.environ[key]='1'
import json,sys,time,platform
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import psutil,torch
from audio_pipeline import AudioPipeline,PipelineConfig
from audio_pipeline.ingestion import read_wav,float_to_pcm
from evaluation.benchmark import benchmark
from evaluation.latency import measure_causal_latency


def main():
    process=psutil.Process();original=process.cpu_affinity();core=min(original);process.cpu_affinity([core]);torch.set_num_threads(1)
    out=ROOT/'reports/model_optimization';x=read_wav(ROOT/'samples/development_noisy.wav').samples
    cfg=PipelineConfig(model='deepfilter_ft_v1_streaming',fail_safe=False,max_chunk_samples=80)
    try:
        controlled=benchmark(x,cfg.model,3,out/'streaming_benchmark')
        runs=[]
        for realtime in (False,True):
            for repeat in range(3):
                result=measure_causal_latency(x,cfg,10,realtime=realtime)
                runs.append({'repeat':repeat+1,**{k:v for k,v in result.items() if k not in ('events','session')}})
        # Bounded 30 seconds of synthetic PCM, generated once and reused.
        # A persistent session, no growing input replay and no batch inference.
        rng=np.random.default_rng(992);chunk=float_to_pcm(rng.normal(0,.02,80).astype(np.float32))
        with AudioPipeline(cfg).create_session() as session:
            memory=[];states=[];start=time.perf_counter()
            for i in range(3000):
                session.process(chunk)
                if i in (99,999,2999):
                    memory.append({'frames':i+1,'rss_bytes':process.memory_info().rss})
                    states.append(session.engine.state_summary())
            elapsed=time.perf_counter()-start
            output_tail=session.flush();metadata=session.get_metadata()
        report={'date':'2026-12-04','profile':cfg.model,'checkpoint_changed':False,'caller_chunk_ms':10,
            'runtime':{'python':platform.python_version(),'torch':torch.__version__,'cuda':torch.version.cuda,'threads':torch.get_num_threads(),
                       'affinity':[core],'affinity_verified':process.cpu_affinity()==[core]},
            'controlled_benchmark':controlled,'causal_repeats':runs,
            'bounded_30_second_stream':{'input_samples':240000,'output_samples':metadata['output_samples'],'processing_seconds_excluding_load':elapsed,
                'throughput_x_excluding_flush_and_load':30/elapsed,'sampled_rss':memory,'state_snapshots':states,
                'flush_output_samples':len(output_tail)//2,'metadata':metadata},
            'scope':'Finite CPU evidence, no device/network jitter guarantee; synthetic endurance is not speech preservation or multilingual acceptance'}
        (out/'streaming_verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        print(json.dumps({'throughput_x':controlled['sustained_stream_throughput_x'],'frame_ms':controlled['inference_frame_ms_mean'],
            'causal_maxima_ms':[r['latency_from_sample_capture']['max_ms'] for r in runs],
            'latency_components':controlled['latency_components'],'endurance_seconds':elapsed,'rss':memory},indent=2))
    finally:process.cpu_affinity(original)


if __name__=='__main__':main()
