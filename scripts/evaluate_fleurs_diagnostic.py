"""Matched preliminary multilingual development probe; downloaded audio stays outside Git."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','RAYON_NUM_THREADS'):os.environ[name]='1'
os.environ.update({'CUDA_VISIBLE_DEVICES':'','TORCH_FORCE_WEIGHTS_ONLY_LOAD':'1','HF_HUB_OFFLINE':'1'})
import gc,hashlib,json,sys,threading,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,psutil,soundfile as sf,torch
from scipy.signal import resample_poly
from audio_pipeline import AudioPipeline,PipelineConfig
from audio_pipeline.adaptive import BlendPolicy,blend_file
from audio_pipeline.noise_simulation import noise,mix_at_snr
from evaluation.audio_metrics import reference_metrics,audio_stats
from evaluation.optimization_acceptance import recognition_metrics
from evaluation.supplier_model import SupplierFileModel,supplier_source,sha,CHECKPOINT_SHA256,CONFIG_SHA256


def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    process=psutil.Process();old=process.cpu_affinity();process.cpu_affinity([min(old)])
    folder=ROOT/'data/local_development/fleurs_diagnostic';manifest=json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
    assert manifest['role']=='development' and manifest['approved_for_optimization'] and not manifest['official_quantum_audio']
    work=ROOT/'work/model-optimization/fleurs-evaluation';work.mkdir(exist_ok=True)
    supplier_source()
    from training.eval import metrics as M
    from training.eval.asr import WhisperASR
    from faster_whisper import WhisperModel
    asr=WhisperASR.__new__(WhisperASR);asr.model_name='Systran/faster-whisper-small@536b0662742c02347bc0e980a01041f333bce120'
    asr.beam_size=5;asr.cache_path=work/'asr-cache.json';asr.cache=json.loads(asr.cache_path.read_text(encoding='utf-8')) if asr.cache_path.exists() else {}
    asr.model=WhisperModel(str(ROOT/'work/model-optimization/asr/faster-whisper-small'),device='cpu',compute_type='int8',cpu_threads=1,num_workers=1,local_files_only=True)
    profiles=['raw','rnnoise','rnnoise_legacy','deepfilter','ft_v1_la2_atten10','ft_v1_la2_atten12','ft_v1_la1_atten10','ft_v1_la0_atten10','adaptive_quiet_only']
    report={'scope':'Preliminary8utterance public read-speech diagnostic, not representative telephone/mixed-language/business or official acceptance',
            'provenance':'reports/model_optimization/fleurs_provenance.json','profiles_predeclared':profiles,'rows':[],
            'asr':{'model':asr.model_name,'device':'cpu','compute_type':'int8','cpu_threads':1,'num_workers':1,'beam_size':5,
                   'language':'Publisherlang sw/en fixed per clip, same across systems','vad_filter':False,'condition_on_previous_text':False,'temperature':'Supplierdefaultfallback'},
            'noise':{'kind':'synthetictraffic','snr_db':5,'seed':'20261204+languageIndex*100+frozenClipIndex','common_gain':'Shared clean/noisy peak safety factor per clip'},
            'affinity':process.cpu_affinity(),'model_initialization_seconds':{},'fallback':False,
            'keyword_metric':'Reference-token recall proxy only, not annotated business key details; acceptance detail gain remains pending',
            'split':'Four frozen tune and four heldout utterances,2ofeachlanguage per split; no speaker-disjoint or population claim',
            'selection':'All9profiles predeclared and run on both splits; tune-only ranking frozen before heldout scoring; no new weights',
            'original_weights_changed':False,'genuine_supplier_streaming':False}
    models={}
    for la in (2,1,0):
        start=time.perf_counter_ns();models[la]=SupplierFileModel(ROOT/f'models/experiments/ft_v1_la{la}')
        report['model_initialization_seconds'][f'la{la}']=(time.perf_counter_ns()-start)/1e9
    pipes={n:AudioPipeline(PipelineConfig(model=n,fail_safe=False)) for n in ('rnnoise','rnnoise_legacy','deepfilter')}
    rss=[];stop=threading.Event()
    def sampler():
        while not stop.wait(.05):rss.append(process.memory_info().rss)
    thread=threading.Thread(target=sampler,daemon=True);thread.start()
    public=ROOT/'reports/model_optimization/fleurs_results.json'
    def save():
        report['sampled_peak_rss_bytes']=max(rss+[process.memory_info().rss])
        public.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    def aggregate(split):
        table={}
        for profile in profiles:
            table[profile]={}
            for lang in ('sw','en','combined'):
                table[profile][lang]={}
                for condition in ('noisy','clean'):
                    rows=[r for r in report['rows'] if r['split']==split and r['profile']==profile and r['condition']==condition and (lang=='combined' or r['language']==lang)]
                    if not rows:continue
                    metrics=recognition_metrics([r['counts'] for r in rows]);duration=sum(r['duration_seconds'] for r in rows)
                    service=sum(r['service_seconds'] or 0 for r in rows)
                    metrics.update(n_clips=len(rows),audio_seconds=duration,throughput_x=duration/service if service else None,
                                   mean_snr_db=float(np.mean([r['signal']['snr_db'] for r in rows])),mean_si_sdr_db=float(np.mean([r['signal']['si_sdr_db'] for r in rows])),
                                   maximum_abs_lag_samples=max(abs(r['residual_lag_samples']) for r in rows),
                                   max_clipping_rate=max(r['stats']['clipping_rate'] for r in rows))
                    table[profile][lang][condition]=metrics
        return table
    try:
        records=sorted(manifest['records'],key=lambda r:(r['split']!='tune',r['language'],r['path']))
        split_done=None
        for number,item in enumerate(records):
            if item['split']=='heldout' and split_done is None:
                report['tune_summary']=aggregate('tune')
                eligible=[];raw=report['tune_summary']['raw']['combined']
                for profile in ('rnnoise','rnnoise_legacy','deepfilter','ft_v1_la2_atten10','ft_v1_la2_atten12','adaptive_quiet_only'):
                    r=report['tune_summary'][profile]['combined']
                    if r['clean']['wer_pct']-raw['clean']['wer_pct']<=1 and r['noisy']['maximum_abs_lag_samples']<=16:
                        eligible.append((r['noisy']['wer_pct'],profile))
                report['frozen_tune_ranking']=[{'wer_pct':w,'profile':p} for w,p in sorted(eligible)]
                report['frozen_tune_choice']=min(eligible)[1] if eligible else None
                report['tune_choice_scope']='Development contender only, no acceptance; raw may still be better; LA1/LA0 excluded based on prior measured alignment failure'
                save();split_done=True
            path=folder/item['path'];assert hashlib.sha256(path.read_bytes()).hexdigest()==item['sha256']
            source,sr=sf.read(path,dtype='float32');assert source.ndim==1 and sr==16000 and np.isfinite(source).all()
            clean=resample_poly(source,1,2).astype(np.float32)
            seed=20261204+(0 if item['language']=='sw' else 100)+manifest['records'].index(item)
            clean,noisy,simulation=mix_at_snr(clean,noise('traffic',len(clean),seed=seed),5)
            words=M.normalize_text(item['reference']).split();details=[[x] for x in dict.fromkeys(words) if len(x)>=4][:3]
            for condition,x in (('noisy',noisy),('clean',clean)):
                outputs={};times={};unrestricted=None;unrestricted_seconds=None
                for profile in profiles:
                    start=time.perf_counter_ns()
                    if profile=='raw':y=x.copy();elapsed=None
                    elif profile in pipes:
                        result=pipes[profile].process_array(x);y=result.audio;assert not result.metadata['fallback'];elapsed=(time.perf_counter_ns()-start)/1e9
                    elif profile=='adaptive_quiet_only':
                        begin=time.perf_counter_ns();unrestricted=models[2].enhance(x,None);neural_time=(time.perf_counter_ns()-begin)/1e9
                        begin=time.perf_counter_ns();y,_=blend_file(x,unrestricted,BlendPolicy(quiet_preservation=True));elapsed=neural_time+(time.perf_counter_ns()-begin)/1e9
                    else:
                        la=2 if '_la2_' in profile else (1 if '_la1_' in profile else 0)
                        db=12 if profile.endswith('12') else 10
                        y=models[la].enhance(x,db);elapsed=(time.perf_counter_ns()-start)/1e9
                    assert y.shape==x.shape and np.isfinite(y).all()
                    hypothesis=asr.transcribe(y,language=item['language']);asr.save()
                    we,rw=M.word_errors(item['reference'],hypothesis);ce,rc=M.char_errors(item['reference'],hypothesis)
                    counts={'word_err':we,'ref_words':rw,'char_err':ce,'ref_chars':rc,'kw_hit':M.keyword_hits(details,hypothesis),'kw_total':len(details)}
                    row={'profile':profile,'language':item['language'],'id':item['id'],'split':item['split'],'condition':condition,
                         'counts':counts,'duration_seconds':len(x)/8000,'output_samples':len(y),'input_samples':len(x),
                         'service_seconds':elapsed,'service_scope':'Current baseline pipeline includes init; supplied model loaded once, separately recorded; adaptive includes actual neural+policy service',
                         'signal':reference_metrics(clean,y),'stats':audio_stats(y),'residual_lag_samples':M.output_lag(x,y),
                         'simulation':simulation,'noise_seed':seed,'fallback':False}
                    report['rows'].append(row)
                    # Full text and audio remain in ignored local development storage.
                    private=work/f"{item['language']}_{item['id']}_{profile}_{condition}.json"
                    private.write_text(json.dumps({'reference':item['reference'],'hypothesis':hypothesis,'row':row},ensure_ascii=False,indent=2),encoding='utf-8')
                    save()
                    print(json.dumps({'clip':number+1,'language':item['language'],'split':item['split'],'profile':profile,'condition':condition,'errors':we,'words':rw,'service_s':elapsed}),flush=True)
        report['tune_summary']=aggregate('tune');report['heldout_summary']=aggregate('heldout')
        report['all_original_assets_unchanged']=sha(ROOT/'models/ft_v1/config.ini')==CONFIG_SHA256 and sha(ROOT/'models/ft_v1/checkpoints/model_126.ckpt.best')==CHECKPOINT_SHA256
        assert report['all_original_assets_unchanged']
        report['completed']=True
    finally:
        stop.set();thread.join(timeout=2);process.cpu_affinity(old);save()


if __name__=='__main__':main()
