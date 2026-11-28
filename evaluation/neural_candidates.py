"""Isolated comparison adapters, never selected by auto or the HTTP model enum.

DPDF spectral path derives from Ceva-IP/DPDFNet commit9bd9844 (Apache-2.0).
CallV4 windows/stream path derives from Stavion-Colquitt HF revisionf5f3710 (MIT).
Model binaries are obtained separately, hash verified, and never bundled here.
These experiments are not declarations of speech preservation or commercial approval.
"""
import hashlib
from pathlib import Path
from time import perf_counter_ns
import numpy as np
from audio_pipeline.denoisers.base import Denoiser
from audio_pipeline.exceptions import AudioError, ModelUnavailable


ASSETS = {
    'dpdfnet_8k': {'bytes': 10188357, 'sha256': '6218f1dbd6e4bac5768c63b7d899fe7b84b3788f2a35c4e246d4ab0946165c5d',
                   'url': 'https://huggingface.co/Ceva-IP/DPDFNet/resolve/dd6818d00f50c836fed43a6243ebe49116de5964/onnx/dpdfnet2_8khz.onnx'},
    'call_v4': {'bytes': 3955503, 'sha256': '5ddb35b6dbf5c4c3c0f7b712282b2d29e266350b208a12c3af174f639669e57b',
                'url': 'https://huggingface.co/Stavion-Colquitt/Call_Denoiser_V4/resolve/f5f3710c414c6c500a2ed38df86e7524029ab64a/call_denoiser_v4.onnx'},
}


def cpu_model(path, candidate):
    path = Path(path); spec = ASSETS[candidate]
    if not path.is_file() or path.stat().st_size != spec['bytes']:
        raise ModelUnavailable('Candidate model missing or wrong size; provision explicitly offline')
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != spec['sha256']:
        raise ModelUnavailable('Candidate artifact SHA256 mismatch')
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise ModelUnavailable('Use the isolated CPU ONNX experiment environment') from exc
    options = ort.SessionOptions(); options.intra_op_num_threads = 1; options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    model = ort.InferenceSession(data, options, providers=['CPUExecutionProvider'])
    if model.get_providers() != ['CPUExecutionProvider']:
        raise ModelUnavailable('Candidate must execute with CPU provider only')
    return model


def signature(model, inputs, outputs):
    for tensors, expected in ((model.get_inputs(), inputs), (model.get_outputs(), outputs)):
        if {t.name: list(t.shape) for t in tensors} != expected or any(t.type != 'tensor(float)' for t in tensors):
            raise ModelUnavailable('Pinned candidate tensor signature mismatch')


class Candidate(Denoiser):
    neural = True
    delay_status = 'Native waveform shift verified against actual official streaming model; availability also includes frame/caller/filter time'

    def _check(self, frame):
        x = np.asarray(frame, dtype=np.float32)
        if self.runtime is None or x.shape != (self.frame_size,) or not np.isfinite(x).all() or np.any(np.abs(x)>4):
            raise AudioError('Candidate requires an open state and one finite normalized frame')
        return x

    def close(self):
        self.runtime = None

    def get_metadata(self):
        return {**super().get_metadata(), 'model_sha256': ASSETS[self.name]['sha256'], 'provider': 'CPUExecutionProvider',
                'experimental': True, 'neural_inference_seconds': self.neural_ns/1e9, 'spectral_dsp_seconds': self.spectral_ns/1e9,
                'acceptance': 'Not selected; candidate comparison only; speech/rights gates remain explicit'}


class DPDFNet8k(Candidate):
    name = 'dpdfnet_8k'; version = 'dd6818d00f50c836fed43a6243ebe49116de5964'
    sample_rate = 8000; frame_size = 80
    # Official variable-length StreamEnhancer has40ms signal shift plus an initial missing hop.
    # Fixed-hop framing returns that missing hop as zeros, yielding50ms waveform shift, not10ms.
    delay_samples = 400

    def __init__(self, path):
        self.runtime = cpu_model(path, self.name)
        signature(self.runtime, {'spec': [1,1,81,2], 'state_in': [37860]}, {'spec_e': [1,1,81,2], 'state_out': [37860]})
        meta = self.runtime.get_modelmeta().custom_metadata_map
        if any(meta.get(k) != v for k,v in {'sample_rate':'8000','n_fft':'160','hop_length':'80','profile':'dpdfnet2_8khz','state_size':'37860','erb_norm_state_size':'81','spec_norm_state_size':'80'}.items()):
            raise ModelUnavailable('DPDF profile/state metadata mismatch')
        self.initial_state = np.zeros(37860, np.float32)
        for key,start,size in (('erb_norm_init',0,81),('spec_norm_init',81,80)):
            values = np.array([float(v) for v in meta[key].split(',')], np.float32)
            if values.shape != (size,) or not np.isfinite(values).all():raise ModelUnavailable('Invalid DPDF normalization state')
            self.initial_state[start:start+size] = values
        indices=np.arange(160);s=np.sin(np.pi*(indices+.5)/160)
        self.window=np.sin(.5*np.pi*s*s).astype(np.float32)
        self.reset()

    def reset(self):
        self.state=self.initial_state.copy();self.previous=np.zeros(80,np.float32);self.tail=np.zeros(80,np.float32)
        self.first=True;self.neural_ns=self.spectral_ns=0

    def process_frame(self,frame):
        x=self._check(frame)
        if self.first:
            self.previous[:]=x;self.first=False
            return np.zeros(80,np.float32)
        start=perf_counter_ns()
        spectrum=np.fft.rfft(np.concatenate((self.previous,x))*self.window)
        inputs=np.stack((spectrum.real,spectrum.imag),axis=-1).astype(np.float32)[None,None]
        self.spectral_ns+=perf_counter_ns()-start
        start=perf_counter_ns();enhanced,state=self.runtime.run(['spec_e','state_out'],{'spec':inputs,'state_in':self.state});self.neural_ns+=perf_counter_ns()-start
        if enhanced.dtype!=np.float32 or enhanced.shape!=(1,1,81,2) or state.dtype!=np.float32 or state.shape!=(37860,) or not np.isfinite(enhanced).all() or not np.isfinite(state).all():
            raise AudioError('Invalid DPDF spectral/state output')
        start=perf_counter_ns();ri=enhanced[0,0]
        time=(np.fft.irfft(ri[:,0]+1j*ri[:,1],n=160)*self.window).astype(np.float32)
        output=self.tail+time[:80];self.tail=time[80:].copy();self.previous[:]=x;self.state=state
        self.spectral_ns+=perf_counter_ns()-start
        return output

    def get_metadata(self):
        return {**super().get_metadata(),'analysis_window_ms':20,'hop_ms':10,'observed_spectral_waveform_shift_ms':40,
                'model_card_license':'apache-2.0','initial_official_window_buffering_ms':20,'fixed_hop_zero_prefix_ms':10}


def call_windows():
    """Official asymmetric512/160sample analysis/synthesis pair, hop80 at16k."""
    k,m,leading=512,80,21
    def hann(n):return .5-.5*np.cos(2*np.pi*np.arange(n)/n)
    large,short=hann(2*(k-m-leading)),hann(2*m)
    analysis=np.zeros(k);synthesis=np.zeros(k)
    analysis[leading:k-m]=np.sqrt(large[:k-m-leading]);analysis[k-m:]=np.sqrt(short[m:])
    region=slice(k-2*m,k-m)
    synthesis[region]=short[:m]/np.maximum(analysis[region],1e-12);synthesis[k-m:]=np.sqrt(short[m:])
    return analysis.astype(np.float32),synthesis[k-2*m:].astype(np.float32)


class CallV4(Candidate):
    name='call_v4';version='f5f3710c414c6c500a2ed38df86e7524029ab64a'
    sample_rate=16000;frame_size=80;delay_samples=80

    def __init__(self,path):
        self.runtime=cpu_model(path,self.name)
        signature(self.runtime,{'mag':[1,1,257],'h':[2,1,256]},{'mask':[1,1,257],'h_out':[2,1,256]})
        self.analysis,self.synthesis=call_windows();self.reset()

    def reset(self):
        self.state=np.zeros((2,1,256),np.float32);self.history=np.zeros(512,np.float32);self.tail=np.zeros(80,np.float32)
        self.neural_ns=self.spectral_ns=0

    def process_frame(self,frame):
        x=self._check(frame);start=perf_counter_ns()
        self.history[:-80]=self.history[80:];self.history[-80:]=x
        spectrum=np.fft.rfft(self.history*self.analysis);magnitude=np.abs(spectrum).astype(np.float32)[None,None]
        self.spectral_ns+=perf_counter_ns()-start
        start=perf_counter_ns();mask,state=self.runtime.run(['mask','h_out'],{'mag':magnitude,'h':self.state});self.neural_ns+=perf_counter_ns()-start
        if mask.dtype!=np.float32 or mask.shape!=(1,1,257) or state.dtype!=np.float32 or state.shape!=(2,1,256) or not np.isfinite(mask).all() or not np.isfinite(state).all() or np.any(mask<0) or np.any(mask>1):
            raise AudioError('Invalid CallV4 mask/state')
        start=perf_counter_ns();segment=np.fft.irfft(spectrum*mask[0,0],512)[352:].astype(np.float32)*self.synthesis
        output=self.tail+segment[:80];self.tail=segment[80:].copy();self.state=state
        self.spectral_ns+=perf_counter_ns()-start
        return output

    def get_metadata(self):
        return {**super().get_metadata(),'analysis_window_ms':32,'synthesis_window_ms':10,'hop_ms':5,
                'model_card_algorithmic_availability_ms':10,'native_waveform_shift_ms':5,
                'model_card_license':'mit','training_data_caveat':'Publisher lists VoiceBank-DEMAND and DNS subsets; individual DNS rights not independently attested',
                'speech_quality_warning':'Observed severe clean/quiet telephone-digit attenuation; not a production/default choice'}
