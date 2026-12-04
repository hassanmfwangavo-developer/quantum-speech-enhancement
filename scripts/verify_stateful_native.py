"""Actual unchanged-model oracle checks; no audio corpus or ASR selection."""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
import psutil
from audio_pipeline.denoisers.deepfilter_stream import DeepFilterStreamingDenoiser
from evaluation.supplier_model import SupplierFileModel


def verify(lookahead=2):
    folder=ROOT/f'models/experiments/ft_v1_la{lookahead}'
    original=SupplierFileModel(folder)
    stream=DeepFilterStreamingDenoiser(folder,attenuation_db=10)
    from df.enhance import df_features,enhance
    rng=np.random.default_rng(412)
    audio=rng.normal(0,.035,480*48).astype(np.float32)
    # Include the official finite-file STFT padding, followed by the model's
    # normalized-zero feature padding. Compare before any waveform alignment.
    padded=np.pad(audio,(0,960))
    spectra,erb,spec=df_features(torch.from_numpy(padded[None]),original.st,96)
    with torch.inference_mode():
        expected=torch.view_as_complex(original.model(spectra.clone(),erb,spec)[0].contiguous())[0,0].numpy()
    native=torch.view_as_complex(spectra.contiguous())[0,0].numpy().copy()
    expected=native*10**(-10/20)+expected*(1-10**(-10/20))
    observed=[];erb_error=[];unit_error=[]
    for i in range(len(native)+lookahead):
        if i<len(native):
            bands,unit=stream.features(native[i])
            erb_error.append(float(np.max(abs(bands-erb[0,0,i].numpy()))))
            unit_error.append(float(np.max(abs(unit-torch.view_as_complex(spec.contiguous())[0,0,i].numpy()))))
            spectrum=native[i]
        else:
            spectrum=np.zeros_like(native[0]);bands=np.zeros(32,np.float32);unit=np.zeros(96,np.complex64)
        out=stream.spectral_step(spectrum,bands,unit)
        if out is not None:observed.append(out)
    actual=np.stack(observed)
    error=float(np.max(abs(actual-expected)))
    assert np.allclose(actual,expected,atol=2e-5,rtol=2e-4),error
    stream.reset()
    incremental=[stream.process_frame(x) for x in audio.reshape(-1,480)]
    stream.begin_flush()
    incremental.extend(stream.process_frame(np.zeros(480,np.float32)) for _ in range(2+lookahead))
    incremental=np.concatenate(incremental)[stream.delay_samples:stream.delay_samples+len(audio)]
    with torch.inference_mode():reference=enhance(original.model,original.st,torch.from_numpy(audio[None]),pad=True,atten_lim_db=10)[0].numpy()
    waveform_error=float(np.max(abs(incremental-reference)))
    assert np.allclose(incremental,reference,atol=2e-5,rtol=2e-4),waveform_error
    return {'lookahead':lookahead,'spectral_max_absolute_error':error,'erb_feature_max_absolute_error':max(erb_error),
            'unit_feature_max_absolute_error':max(unit_error),'native_waveform_max_absolute_error':waveform_error,
            'native_waveform_samples':len(incremental),'state':stream.state_summary(),'passed':True}


if __name__=='__main__':
    psutil.Process().cpu_affinity([0]);torch.set_num_threads(1)
    results=[verify(i) for i in (2,0)]
    report={'oracle':'Unmodified supplier weights and official DeepFilterNet 0.5.6 batched forward/enhance',
            'seed':412,'cpu_affinity':[0],'results':results}
    (ROOT/'reports/model_optimization/native_streaming_equivalence.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))
