"""Prepare supplier meta.csv or evaluate a frozen, development-only manifest."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','RAYON_NUM_THREADS'):os.environ[key]='1'
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1';os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse,csv,json,re,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import psutil,torch
from audio_pipeline import PipelineConfig
from dataclasses import asdict
from evaluation.streaming_development import evaluate_development,file_sha,reject_official_path


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--manifest',required=True)
    parser.add_argument('--output');parser.add_argument('--prepare-data-root');parser.add_argument('--model-directory');parser.add_argument('--asr-directory')
    parser.add_argument('--transcripts-verified',action='store_true');parser.add_argument('--limit',type=int,default=8)
    args=parser.parse_args();target=Path(args.manifest).resolve()
    if args.prepare_data_root:
        if not args.transcripts_verified or not args.model_directory or not args.asr_directory:parser.error('Preparation needs verified real transcripts and explicit existing model/ASR directories')
        if not 1<=args.limit<=500:parser.error('Use a bounded 1..500 pair limit')
        root=Path(args.prepare_data_root).resolve()
        reject_official_path(root)
        if root.name!='dev' or root.parent.name!='sim_v1':parser.error('Provide the actual supplier sim_v1/dev root explicitly')
        with (root/'meta.csv').open(encoding='utf-8-sig',newline='') as file:rows=sorted(csv.DictReader(file),key=lambda r:r['id'])[:args.limit]
        folder=Path(args.model_directory).resolve();manifest=folder/'streaming-model.json'
        if manifest.exists():identity=json.loads(manifest.read_text(encoding='utf-8'));identity={k:identity[k] for k in ('checkpoint_sha256','config_sha256')}
        else:identity={'checkpoint_sha256':file_sha(folder/'checkpoints/model_126.ckpt.best'),'config_sha256':file_sha(folder/'config.ini')}
        records=[]
        for row in rows:
            if not re.fullmatch(r'dev_[0-9]{6}',row['id']) or not row.get('transcript','').strip() or row.get('lang') not in ('sw','en','mixed'):
                raise ValueError('Supplier dev metadata needs full-utterance references, safe dev IDs and language labels')
            record={'id':row['id'],'reference':row['transcript'],'language':row['lang']}
            for condition in ('clean','noisy'):
                name=condition+'/'+row['id']+'.wav';record[condition+'_audio']=name;record[condition+'_sha256']=file_sha(root/name)
            records.append(record)
        cfg=PipelineConfig(model='deepfilter_ft_v1_streaming',model_path=str(folder),max_chunk_samples=80,fail_safe=False)
        asr_folder=Path(args.asr_directory).resolve()
        spec={'purpose':'development','dataset':'sim_v1/dev','audio_root':str(root),'official_quantum_audio':False,
            'approved_for_optimization':True,'transcripts_verified':True,'pipeline':asdict(cfg),'model_identity':identity,
            'asr':{'directory':str(asr_folder),'artifacts':{name:file_sha(asr_folder/name) for name in ('model.bin','config.json','tokenizer.json','vocabulary.txt')}},'records':records}
        if target.exists():raise ValueError('Preserve the frozen manifest; choose a new output path')
        if target.is_relative_to(ROOT) and not target.is_relative_to(ROOT/'data/local_development'):raise ValueError('Keep private transcripts under ignored data/local_development or outside the repository')
        target.parent.mkdir(parents=True,exist_ok=True);target.write_text(json.dumps(spec,ensure_ascii=False,indent=2),encoding='utf-8')
        print('Frozen development manifest prepared; no enhancement, ASR or official evaluation performed.');return
    if not args.output:parser.error('--output is required for aggregate evaluation')
    process=psutil.Process();old=process.cpu_affinity();process.cpu_affinity([min(old)]);torch.set_num_threads(1)
    try:
        result=evaluate_development(target);result['one_core_affinity_verified']=len(process.cpu_affinity())==1
        output=Path(args.output);output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
        print('Aggregate development streaming WER written; no transcripts exported or official evaluation run.')
    finally:process.cpu_affinity(old)


if __name__=='__main__':main()
