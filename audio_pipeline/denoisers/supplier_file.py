"""Explicit experimental ft_v1 file profile; executes only in its isolated CPU venv."""
from pathlib import Path
import tempfile
import numpy as np
from ..control import ProcessingControl
from ..exceptions import ModelUnavailable
from ..ingestion import read_wav,write_wav

ROOT=Path(__file__).resolve().parents[2]


class SupplierFile:
    sample_rate=8000
    def __init__(self):
        self.python=ROOT/'work/model-optimization/venv/Scripts/python.exe'
        self.folder=ROOT/'models/experiments/ft_v1_la2'
        if not self.python.is_file() or not (self.folder/'checkpoints/model_126.ckpt.best').is_file():
            raise ModelUnavailable('Explicit experimental ft_v1 CPU environment/variant missing; provision separately, no automatic download')
        try:
            from evaluation.supplier_model import verify_variant_configuration
            if verify_variant_configuration(self.folder)[0]!=2:raise ValueError('LA2 profile required')
        except (OSError,ValueError) as exc:raise ModelUnavailable('Supplier variant configuration identity failed') from exc

    def get_metadata(self):
        from evaluation.supplier_model import CHECKPOINT_SHA256,SUPPLIER_REVISION
        return {'name':'deepfilter_ft_v1_experimental','version':'ft_v1-inference-atten10-la2','neural':True,
                'streaming':False,'sample_rate':8000,'frame_size':None,'checkpoint_sha256':CHECKPOINT_SHA256,
                'supplier_revision':SUPPLIER_REVISION,'weights_changed':False,'attenuation_db':10,
                'algorithmic_delay_ms':40,'algorithmic_delay_status':'Supplier estimate only, not actual capture-to-output measurement',
                'causal_latency_ms':None,'development_only':True,'accepted':False,'commercial_approval':False,
                'selection':'Explicit experimental file profile; original supplier weights and modern default unchanged',
                'file_runtime_mode':'Bounded persistent isolated worker caches weights; per-file processing resets; not genuine streaming',
                'warning':'This profile is file-only; the separate deepfilter_ft_v1_streaming profile implements incremental PCM. Representative WER acceptance remains pending.'}

    def process_audio(self,x,control=None):
        control=control or ProcessingControl(120);control.check()
        scratch=ROOT/'work/model-optimization';scratch.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='file-worker-',dir=scratch) as temporary:
            folder=Path(temporary);write_wav(folder/'input.wav',x,8000)
            from .supplier_worker import run_file
            run_file(self.python,folder/'input.wav',folder/'output.wav',control)
            control.check()
            if not (folder/'output.wav').is_file():raise ModelUnavailable('Supplier experimental worker did not return audio')
            audio=read_wav(folder/'output.wav')
            if audio.sample_rate!=8000 or audio.samples.shape!=np.shape(x) or not np.isfinite(audio.samples).all():
                raise ModelUnavailable('Supplier output violated telephone duration/format contract')
            return audio.samples
