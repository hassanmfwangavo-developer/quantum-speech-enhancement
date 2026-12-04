"""Actual safe CPU checkpoint/load/inference probe before larger experiments."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','RAYON_NUM_THREADS'):os.environ[key]='1'
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['TORCH_FORCE_WEIGHTS_ONLY_LOAD']='1';os.environ['HF_HUB_OFFLINE']='1'
import hashlib,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,psutil,torch
from evaluation.supplier_model import SupplierFileModel,safe_state_dict,sha,CONFIG_SHA256,CHECKPOINT_SHA256
from audio_pipeline.ingestion import read_wav
from evaluation.audio_metrics import reference_metrics,audio_stats


def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    process=psutil.Process();old=process.cpu_affinity();process.cpu_affinity([min(old)])
    report={'torch':torch.__version__,'cuda_runtime':torch.version.cuda,'affinity':process.cpu_affinity(),'variants':{}}
    try:
        state=safe_state_dict(ROOT/'models/ft_v1/checkpoints/model_126.ckpt.best')
        report['safe_checkpoint']={'tensors':len(state),'values':sum(t.numel() for t in state.values()),
                                   'finite':True,'weights_only':True,'unrestricted_retry':False,
                                   'shapes':{k:list(v.shape) for k,v in state.items()}}
        x=read_wav(ROOT/'samples/development_noisy.wav').samples;c=read_wav(ROOT/'samples/development_clean.wav').samples
        for la in (2,1,0):
            begin=time.perf_counter_ns();m=SupplierFileModel(ROOT/f'models/experiments/ft_v1_la{la}');init=(time.perf_counter_ns()-begin)/1e9
            m.enhance(x,10);times=[]
            for repeat in range(3):
                begin=time.perf_counter_ns();y=m.enhance(x,10);times.append((time.perf_counter_ns()-begin)/1e9)
            unrestricted=m.enhance(x,None);zero=m.enhance(x,0)
            assert np.allclose(zero,unrestricted,atol=1e-6)
            assert np.array_equal(y,m.enhance(x,10))
            report['variants'][f'la{la}']={'metadata':m.metadata(),'init_seconds':init,'file_service_seconds':times,
                                        'steady_file_x':len(x)/8000/float(np.mean(times)),
                                        'stats':audio_stats(y),'metrics':reference_metrics(c,y),
                                        'attenuation0_matches_unrestricted':True,'repeat_determinism':True,'rss_snapshot_bytes':process.memory_info().rss}
            print(json.dumps({'lookahead':la,'initialization_s':init,'file_x':report['variants'][f'la{la}']['steady_file_x'],'metrics':report['variants'][f'la{la}']['metrics']}),flush=True)
            del m
        report['original_config_unchanged']=sha(ROOT/'models/ft_v1/config.ini')==CONFIG_SHA256
        report['original_checkpoint_unchanged']=sha(ROOT/'models/ft_v1/checkpoints/model_126.ckpt.best')==CHECKPOINT_SHA256
        assert report['original_config_unchanged'] and report['original_checkpoint_unchanged']
    finally:
        process.cpu_affinity(old)
        (ROOT/'reports/model_optimization/safe_cpu_probe.json').write_text(json.dumps(report,indent=2),encoding='utf-8')


if __name__=='__main__':main()
