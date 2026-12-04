"""Offline integration preflight, never automatic model or QI acceptance."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','RAYON_NUM_THREADS'):os.environ[key]='1'
os.environ['HF_HUB_OFFLINE']='1';os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import psutil,torch
from audio_pipeline import AudioPipeline,PipelineConfig
from audio_pipeline.ingestion import read_wav,float_to_pcm
from evaluation.streaming_validation import native_equivalence
from evaluation.supplier_model import sha,CONFIG_SHA256,CHECKPOINT_SHA256


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--model-directory',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args();folder=Path(args.model_directory).resolve()
    process=psutil.Process();old=process.cpu_affinity();process.cpu_affinity([min(old)]);torch.set_num_threads(1)
    try:
        assert sha(ROOT/'models/ft_v1/config.ini')==CONFIG_SHA256
        assert sha(ROOT/'models/ft_v1/checkpoints/model_126.ckpt.best')==CHECKPOINT_SHA256
        oracle=native_equivalence(folder)
        cfg=PipelineConfig(model='deepfilter_ft_v1_streaming',model_path=str(folder),max_chunk_samples=80,fail_safe=False)
        pcm=float_to_pcm(read_wav(ROOT/'samples/development_noisy.wav').samples)
        with AudioPipeline(cfg).create_session() as session:
            chunks=[session.process(pcm[i:i+160]) for i in range(0,len(pcm),160)]
            chunks.append(session.flush());metadata=session.get_metadata()
        assert len(b''.join(chunks))==len(pcm) and not metadata['fallback'] and metadata['model']['streaming']
        metadata['model']['source'].pop('model_dir',None)
        report={'date':'2026-12-04','bundle_version':folder.name,'future_manifest_present':(folder/'streaming-model.json').is_file(),
            'integration_preflight':'passed','native_equivalence':oracle,'ten_ms_pcm_samples':len(pcm)//2,
            'metadata':metadata,'original_ft_v1_unchanged':True,'checkpoint_modified':False,'lookahead_modified':False,
            'supplier_sequential_vectors':'pending owner-provided vectors','sim_v1_dev_wer':'pending data access and frozen ASR',
            'rights_and_speech_review':'pending owner evidence','final_QI_evaluation':'not run; locked until final selection',
            'model_accepted':False,'scope':'Actual integration checks only; configuration-only old-weight LA0 is not trained Run B or acceptance'}
        target=Path(args.output);target.parent.mkdir(parents=True,exist_ok=True);target.write_text(json.dumps(report,indent=2),encoding='utf-8')
        print(json.dumps({'integration_preflight':'passed','native_equivalence':oracle,'model_accepted':False},indent=2))
    finally:process.cpu_affinity(old)


if __name__=='__main__':main()
