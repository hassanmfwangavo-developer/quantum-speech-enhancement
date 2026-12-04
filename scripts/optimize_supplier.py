"""Short one-core public-data diagnostic: actual ft_v1 attenuation, LA copies and ablations.

No official/private clips, training, weight modification or production selection.
Uses the supplier's actual ASR method with explicit CPU threads and local pinned weights.
"""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','RAYON_NUM_THREADS'):
    os.environ[name]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['TORCH_FORCE_WEIGHTS_ONLY_LOAD']='1'
os.environ['HF_HUB_OFFLINE']='1'
import argparse
import csv
import gc
import hashlib
import json
from pathlib import Path
import sys
import threading
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import psutil
from audio_pipeline import AudioPipeline,PipelineConfig
from audio_pipeline.adaptive import BlendPolicy,blend_file
from audio_pipeline.ingestion import read_wav,write_wav
from evaluation.audio_metrics import reference_metrics,audio_stats
from evaluation.optimization_acceptance import recognition_metrics,assess
from evaluation.supplier_model import SupplierFileModel,CHECKPOINT_SHA256,CONFIG_SHA256,sha


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--without-asr',action='store_true')
    parser.add_argument('--output',default='reports/model_optimization/experiments.json')
    args=parser.parse_args()
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    process=psutil.Process();old=process.cpu_affinity();process.cpu_affinity([min(old)])
    work=ROOT/'work/model-optimization';audio_dir=work/'diagnostic-audio';audio_dir.mkdir(exist_ok=True)
    clean=read_wav(ROOT/'samples/development_clean.wav').samples
    noisy=read_wav(ROOT/'samples/development_noisy.wav').samples
    source=work/'supplier';sys.path.insert(0,str(source))
    from training.eval import metrics as M
    rss=[];stop=threading.Event()
    def sample():
        while not stop.wait(.05):rss.append(process.memory_info().rss)
    sampler=threading.Thread(target=sample,daemon=True);sampler.start()
    report={'dataset':{'source':'samples/manifest.json','license':'CC-BY-SA-4.0','reference':'zero one two',
                       'transcript_provenance':'Existing FSDD filename digit labels; not a new verbatim review',
                       'scope':'Three public English digits from one speaker; diagnostic only, not representative multilingual acceptance',
                       'selection':'No representative parameter selection; all candidate settings predeclared',
                       'split_plan':{'tune':['0_jackson_10.wav','1_jackson_10.wav'],'heldout':['2_jackson_10.wav'],
                                     'limitations':'Utterance-disjoint only; same speaker; no separate representative validation available'},
                       'official_data_used':False},'asr':None,'rows':[],'models':{},'environment':{'affinity':process.cpu_affinity(),'torch':torch.__version__,'torch_cuda':torch.version.cuda},
            'original_assets':{'checkpoint_sha256':CHECKPOINT_SHA256,'config_sha256':CONFIG_SHA256},
            'optional_metrics':{'pesq':None,'pesq_reason':'No compatible prebuiltWindowsPESQ; no compiler installation requested','stoi':'pystoi0.4.1 when finite'},
            'acceptance':'No candidate fully accepted; representative/heldout recognition, genuine supplier streaming and official acceptance are unverified'}
    asr=None
    cache_path=work/'diagnostic-asr-cache.json'
    if not args.without_asr:
        from faster_whisper import WhisperModel
        from training.eval.asr import WhisperASR
        asr=WhisperASR.__new__(WhisperASR)
        asr.model_name='Systran/faster-whisper-small@536b0662742c02347bc0e980a01041f333bce120'
        asr.beam_size=5;asr.cache_path=cache_path
        asr.cache=json.loads(cache_path.read_text(encoding='utf-8')) if cache_path.exists() else {}
        asr.model=WhisperModel(str(work/'asr/faster-whisper-small'),device='cpu',compute_type='int8',cpu_threads=1,num_workers=1,local_files_only=True)
        report['asr']={'model':asr.model_name,'device':'cpu','compute_type':'int8','cpu_threads':1,'num_workers':1,'beam_size':5,
                       'language':'en','vad_filter':False,'condition_on_previous_text':False,'temperature':'supplier method retains faster-whisper default fallback',
                       'implementation':'Unchanged supplier WhisperASR.transcribe; constructor adapted for explicit one-core local-only runtime'}
    def record(name,condition,x,y,seconds,meta):
        assert y.shape==x.shape and np.isfinite(y).all()
        ref=clean*(.1 if condition=='quiet_noisy' else 1)
        metrics=reference_metrics(ref,y);active=np.abs(clean)>.01
        row={'system':name,'condition':condition,'duration_seconds':len(x)/8000,'service_seconds':seconds,
             'throughput_x':len(x)/8000/max(seconds,1e-12) if seconds is not None else None,'metrics':metrics,'stats':audio_stats(y),
             'active_speech_level_change_db':float(20*np.log10(max(np.sqrt(np.mean(y[active]**2)),1e-12)/np.sqrt(np.mean(ref[active]**2)))),
             'residual_lag_samples':M.output_lag(x,y),'metadata':meta,'exact_duration':len(y)==len(x),'causal_latency_ms':None,
             'note':'File alignment/lag and service duration do not establish live causal latency'}
        try:
            from pystoi import stoi
            value=float(stoi(ref,y,8000,extended=False));row['stoi']=value if np.isfinite(value) else None
        except (ImportError,ValueError) as exc:row['stoi']=None;row['stoi_reason']=type(exc).__name__
        if asr:
            hypothesis=asr.transcribe(y,language='en');asr.save()
            we,rw=M.word_errors('zero one two',hypothesis);ce,rc=M.char_errors('zero one two',hypothesis)
            counts={'word_err':we,'ref_words':rw,'char_err':ce,'ref_chars':rc,'kw_hit':M.keyword_hits([['zero'],['one'],['two']],hypothesis),'kw_total':3}
            row.update(hypothesis=hypothesis,counts=counts,recognition=recognition_metrics([counts]))
        report['rows'].append(row)
        write_wav(audio_dir/(name+'_'+condition+'.wav'),y)
        Path(ROOT/args.output).write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
        print(json.dumps({'system':name,'condition':condition,'snr':metrics['snr_db'],'lag':row['residual_lag_samples'],'wer':row.get('recognition',{}).get('wer_pct'),'file_x':row['throughput_x']}),flush=True)
    try:
        conditions=[('noisy',noisy),('clean',clean),('quiet_noisy',noisy*.1)]
        for label,x in conditions:record('raw',label,x,x.copy(),None,{'neural':False,'streaming':True,'control':'Explicit raw bypass, not attenuation0; service timing not measured'})
        for name in ('rnnoise','rnnoise_legacy','deepfilter'):
            pipe=AudioPipeline(PipelineConfig(model=name,fail_safe=False))
            for label,x in conditions:
                begin=time.perf_counter_ns();r=pipe.process_array(x);seconds=(time.perf_counter_ns()-begin)/1e9
                assert not r.metadata['fallback'];record(name,label,x,r.audio,seconds,r.metadata)
        for la in (2,1,0):
            begin=time.perf_counter_ns();engine=SupplierFileModel(ROOT/f'models/experiments/ft_v1_la{la}')
            report['models'][f'la{la}']={**engine.metadata(),'initialization_seconds':(time.perf_counter_ns()-begin)/1e9}
            engine.enhance(noisy,10) # one declared warmup per architecture
            dbs=[1,3,5,7,10,12,15,20,None] if la==2 else [10,None]
            unrestricted={}
            for db in dbs:
                name=f'ft_v1_la{la}_atten{db if db is not None else "unrestricted"}'
                for label,x in conditions:
                    begin=time.perf_counter_ns();y=engine.enhance(x,db);seconds=(time.perf_counter_ns()-begin)/1e9
                    record(name,label,x,y,seconds,{**engine.metadata(),'attenuation_db':db,'model_initialization_excluded':True})
                    if db is None:unrestricted[label]=y
            zero=engine.enhance(noisy,0)
            assert np.allclose(zero,unrestricted['noisy'],atol=1e-6),'Attenuation0 must equal unrestricted, not raw'
            report['models'][f'la{la}']['attenuation0_equals_unrestricted']=True
            if la==2:
                policies={'fixed_wet':BlendPolicy(), 'snr_only':BlendPolicy(adaptive_snr=True),
                          'quiet_only':BlendPolicy(quiet_preservation=True), 'clean_bypass_only':BlendPolicy(clean_bypass=True),
                          'normalization_only':BlendPolicy(normalize=True), 'combined':BlendPolicy(True,True,True,True)}
                for pname,policy in policies.items():
                    for label,x in conditions:
                        begin=time.perf_counter_ns();y,meta=blend_file(x,unrestricted[label],policy);seconds=(time.perf_counter_ns()-begin)/1e9
                        record('adaptive_'+pname,label,x,y,seconds,{**meta,'model_source':'ft_v1_la2_unrestricted','streaming':False,'timing_scope':'Policy-only service, cached actual neural file output; not complete model throughput'})
            del engine;gc.collect()
        assert sha(ROOT/'models/ft_v1/config.ini')==CONFIG_SHA256
        assert sha(ROOT/'models/ft_v1/checkpoints/model_126.ckpt.best')==CHECKPOINT_SHA256
        report['original_assets_unchanged']=True
    finally:
        stop.set();sampler.join(timeout=2);process.cpu_affinity(old)
        report['sampled_peak_rss_bytes']=max(rss+[process.memory_info().rss]);report['memory_scope']='50ms sampledRSS, not process highwater or long-run bound'
        Path(ROOT/args.output).write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')


if __name__=='__main__':main()
