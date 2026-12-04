"""Isolated actual CPU inference worker; no downloading or unrestricted pickle."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','RAYON_NUM_THREADS'):os.environ[name]='1'
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['TORCH_FORCE_WEIGHTS_ONLY_LOAD']='1';os.environ['HF_HUB_OFFLINE']='1'
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import psutil,torch
from audio_pipeline.ingestion import read_wav,write_wav
from evaluation.supplier_model import SupplierFileModel


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input');parser.add_argument('--output');parser.add_argument('--serve',action='store_true')
    args=parser.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1)
    process=psutil.Process();process.cpu_affinity([min(process.cpu_affinity())])
    model=SupplierFileModel(ROOT/'models/experiments/ft_v1_la2')
    def enhance(input_path,output_path):
        x=read_wav(input_path).samples;y=model.enhance(x,10);write_wav(output_path,y,8000)
        return {'ok':True,'model':model.metadata(),'affinity':process.cpu_affinity(),'samples':len(y),'offline':True,'streaming':False}
    if args.serve:
        print(json.dumps({'ready':True,'model':model.metadata(),'streaming':False}),flush=True)
        # EOF on the private parent pipe ends the worker if the parent exits.
        for line in sys.stdin:
            try:
                if len(line)>65536:raise ValueError('Request too large')
                request=json.loads(line)
                print(json.dumps(enhance(request['input'],request['output'])),flush=True)
            except Exception as exc:print(json.dumps({'ok':False,'error':type(exc).__name__+':'+str(exc)[:400]}),flush=True)
    else:
        if not args.input or not args.output:parser.error('--input and --output required unless --serve')
        print(json.dumps(enhance(args.input,args.output)))


if __name__=='__main__':main()
