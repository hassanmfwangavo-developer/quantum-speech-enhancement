"""Selective local supplier source extraction and immutable asset manifest; no Git fetch/merge."""
import argparse
import configparser
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluation.supplier_model import SUPPLIER_REVISION,CHECKPOINT_SHA256,CONFIG_SHA256,sha


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--make-variants',action='store_true',help='Requires the approved isolated PyTorch/DF environment')
    args=parser.parse_args()
    source=ROOT/'work/model-optimization/supplier';source.mkdir(parents=True,exist_ok=True)
    paths=subprocess.check_output(['git','ls-tree','-r','--name-only',SUPPLIER_REVISION],cwd=ROOT,text=True).splitlines()
    records=[]
    for name in paths:
        if not (name.startswith('training/') or name in ('docs/HANDOVER_Gloria.md','docs/PLAN_Claverfred_Model_Training.md')):continue
        data=subprocess.check_output(['git','show',SUPPLIER_REVISION+':'+name],cwd=ROOT)
        target=source/name;target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists() and target.read_bytes()!=data:raise RuntimeError('Preserve existing changed supplier extraction; do not overwrite it')
        target.write_bytes(data);records.append({'path':name,'sha256':hashlib.sha256(data).hexdigest(),'bytes':len(data)})
    (source/'SOURCE_MANIFEST.json').write_text(json.dumps({'source_revision':SUPPLIER_REVISION,'attribution':'Claverfred, supplier model-training branch','files':records,'method':'Selective local Git object extraction; no merge/fetch/push'},indent=2),encoding='utf-8')
    original=ROOT/'models/ft_v1'
    if sha(original/'config.ini')!=CONFIG_SHA256 or sha(original/'checkpoints/model_126.ckpt.best')!=CHECKPOINT_SHA256:
        raise RuntimeError('Original supplied assets differ from recorded identity')
    if args.make_variants:
        import os
        os.environ['TORCH_FORCE_WEIGHTS_ONLY_LOAD']='1';os.environ['CUDA_VISIBLE_DEVICES']=''
        from evaluation.supplier_model import supplier_source
        wrapper=supplier_source()
        for lookahead in (2,1,0):
            target=ROOT/'models/experiments'/f'ft_v1_la{lookahead}'
            # Supplier helper recursively deletes an existing destination: forbid it.
            # This wrapper only invokes it on verified nonexistent child paths.
            if target.exists():
                config=configparser.ConfigParser();config.read(target/'config.ini')
                if (sha(target/'checkpoints/model_126.ckpt.best')!=CHECKPOINT_SHA256 or
                    config.getint('df','df_lookahead')!=lookahead or config.getint('deepfilternet','conv_lookahead')!=lookahead):
                    raise RuntimeError('Existing variant identity differs; preserve it and choose a separate directory')
                continue
            target.parent.mkdir(parents=True,exist_ok=True)
            wrapper.make_variant_dir(str(original),str(target),lookahead,lookahead)
            assert sha(target/'checkpoints/model_126.ckpt.best')==CHECKPOINT_SHA256
        assert sha(original/'config.ini')==CONFIG_SHA256
        assert sha(original/'checkpoints/model_126.ckpt.best')==CHECKPOINT_SHA256
    print(json.dumps({'source_revision':SUPPLIER_REVISION,'extracted_files':len(records),'variants_created':args.make_variants,'checkpoint_sha256':CHECKPOINT_SHA256},indent=2))


if __name__=='__main__':main()
