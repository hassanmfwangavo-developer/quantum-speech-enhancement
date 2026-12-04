"""Explicit isolated CPU experiment loader for Claverfred's unchanged ft_v1.

This is file-only. It neither implements streaming nor grants model acceptance.
Supplier source is extracted by scripts/prepare_supplier_experiment.py.
"""
import configparser
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
from threading import RLock

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
CHECKPOINT_SHA256='a03e501454f8cbf8b2c10a987a0b94ede2be217e2f9ccf52d20d121583cade32'
CONFIG_SHA256='415eb925d44990d938fb739f514aa3662c1ec0ea836cff044fa1291b82cb4290'
SUPPLIER_REVISION='979f505426141ac60fca9138f305f91a63159237'
_loader_lock=RLock()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_variant_configuration(folder):
    original=ROOT/'models/ft_v1/config.ini'
    if sha(original)!=CONFIG_SHA256:
        raise ValueError('Original configuration identity differs from recorded source')
    baseline=configparser.ConfigParser();baseline.read(original,encoding='utf-8')
    actual=configparser.ConfigParser();actual.read(Path(folder)/'config.ini',encoding='utf-8')
    la=actual.getint('df','df_lookahead')
    if la not in (0,1,2) or actual.getint('deepfilternet','conv_lookahead')!=la:
        raise ValueError('Only the three declared lookahead copies are supported')
    baseline['df']['df_lookahead']=str(la);baseline['deepfilternet']['conv_lookahead']=str(la)
    if {s:dict(actual[s]) for s in actual.sections()}!={s:dict(baseline[s]) for s in baseline.sections()}:
        raise ValueError('Variant changes more than the two declared lookahead settings')
    return la,sha(Path(folder)/'config.ini')


def supplier_source():
    source=ROOT/'work/model-optimization/supplier'
    manifest=json.loads((source/'SOURCE_MANIFEST.json').read_text(encoding='utf-8'))
    if manifest['source_revision']!=SUPPLIER_REVISION:
        raise ValueError('Supplier source revision differs from reviewed revision')
    for item in manifest['files']:
        if sha(source/item['path'])!=item['sha256']:
            raise ValueError('Supplier source was changed; preserve attribution and review changes explicitly')
    if str(source) not in sys.path:sys.path.insert(0,str(source))
    return importlib.import_module('training.finetune.dfwrap')


def safe_state_dict(path):
    import torch
    if tuple(int(x) for x in torch.__version__.split('+')[0].split('.')[:2])<(2,6):
        raise RuntimeError('Use the approved patched CPU PyTorch runtime>=2.6')
    if torch.version.cuda is not None:
        raise RuntimeError('GPU-enabled PyTorch is not permitted in this experiment')
    # Explicit restricted unpickler; never retry with unrestricted pickle or allowlists.
    state=torch.load(path,map_location='cpu',weights_only=True)
    if not isinstance(state,dict) or not state or any(not isinstance(k,str) or not isinstance(v,torch.Tensor) for k,v in state.items()):
        raise ValueError('Expected a plain named tensor state_dict')
    if any(not torch.isfinite(v).all() for v in state.values()):
        raise ValueError('Checkpoint contains nonfinite tensors')
    return state


class SupplierFileModel:
    def __init__(self,model_dir):
        import torch
        self.folder=Path(model_dir).resolve()
        original=(ROOT/'models/ft_v1').resolve()
        if self.folder==original:
            raise ValueError('Use a separate ignored experimental copy, not the original supplier folder')
        if not self.folder.is_relative_to((ROOT/'models/experiments').resolve()):
            raise ValueError('Experimental model directory must be under ignored models/experiments')
        self.lookahead,self.config_sha256=verify_variant_configuration(self.folder)
        checkpoint=self.folder/'checkpoints/model_126.ckpt.best'
        if sha(checkpoint)!=CHECKPOINT_SHA256:
            raise ValueError('Original checkpoint identity mismatch')
        state=safe_state_dict(checkpoint)
        os.environ['TORCH_FORCE_WEIGHTS_ONLY_LOAD']='1'
        os.environ['CUDA_VISIBLE_DEVICES']=''
        torch.set_num_threads(1)
        with _loader_lock:
            wrapper=supplier_source()
            self.model,self.st,self.info=wrapper.load(str(self.folder))
            self.model=self.model.to('cpu').eval()
            # Upstream read_cp uses permissive missing/size handling. Strict reload
            # verifies every expected parameter; do not silently keep random weights.
            remapped={k.replace('clc','df'):v for k,v in state.items()}
            self.model.load_state_dict(remapped,strict=True)
        self.wrapper=wrapper
        self.checkpoint_sha256=sha(checkpoint)
        self.parameter_count=sum(p.numel() for p in self.model.parameters())

    def enhance(self,samples,attenuation_db=10):
        x=np.asarray(samples,dtype=np.float32)
        if x.ndim!=1 or not 0<len(x)<=480000 or not np.isfinite(x).all():
            raise ValueError('Bounded finite mono telephone array required')
        if attenuation_db is not None and (not np.isfinite(attenuation_db) or attenuation_db<0):
            raise ValueError('Use nonnegative dB or None for unrestricted; raw bypass is separate')
        y=self.wrapper.enhance_8k(self.model,self.st,x,atten_lim_db=attenuation_db)
        if y.shape!=x.shape or not np.isfinite(y).all():
            raise RuntimeError('Supplier output is nonfinite or changed duration')
        return y.astype(np.float32)

    def metadata(self):
        return {**self.info,'name':'deepfilter_ft_v1_experiment','neural':True,'supplier_revision':SUPPLIER_REVISION,'config_sha256':self.config_sha256,
                'checkpoint_sha256':self.checkpoint_sha256,'parameters':self.parameter_count,
                'weights_changed':False,'safe_loading':'torch.load(weights_only=True), CPU, no unrestricted retry',
                'streaming':False,'causal_latency_ms':None,'accepted':False,
                'latency_scope':'Supplier algorithmic formula only; file alignment is not live causal latency',
                'attenuation':'dB>0:original_spectrum*10^(-dB/20)+enhanced_spectrum*(1-10^(-dB/20));0/None:unrestricted;raw:explicit bypass'}
