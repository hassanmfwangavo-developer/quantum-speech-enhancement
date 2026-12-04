"""Native batch oracle for an explicitly supplied compatible streaming bundle."""
from pathlib import Path
import numpy as np
import torch
from audio_pipeline.denoisers.deepfilter_stream import DeepFilterStreamingDenoiser,load_bundle


def native_equivalence(model_directory,*,seed=412,attenuation_db=10):
    """Compare unchanged batch weights and stateful execution, including EOS.

    This tests the actual new checkpoint when one is supplied; an LA0 copy of
    old weights tests only the API and must never be labeled trained Run B.
    """
    original,state,_=load_bundle(Path(model_directory))
    stream=DeepFilterStreamingDenoiser(model_directory,attenuation_db=attenuation_db)
    from df.enhance import df_features,enhance
    hop=stream.frame_size;fft=stream.fft_size;bins=stream.nb_df;lookahead=stream.lookahead
    audio=np.random.default_rng(seed).normal(0,.035,hop*48).astype(np.float32)
    padded=np.pad(audio,(0,fft))
    with torch.inference_mode():
        spectra,erb,spec=df_features(torch.from_numpy(padded[None]),state,bins)
        expected=torch.view_as_complex(original(spectra.clone(),erb,spec)[0].contiguous())[0,0].numpy()
        native=torch.view_as_complex(spectra.contiguous())[0,0].numpy().copy()
        if attenuation_db:
            dry=10**(-attenuation_db/20);expected=native*dry+expected*(1-dry)
        observed=[]
        for i in range(len(native)+lookahead):
            if i<len(native):spectrum=native[i];bands,unit=stream.features(spectrum)
            else:spectrum=np.zeros(fft//2+1,np.complex64);bands=np.zeros(stream.nb_erb,np.float32);unit=np.zeros(bins,np.complex64)
            value=stream.spectral_step(spectrum,bands,unit)
            if value is not None:observed.append(value)
        spectral_error=float(np.max(abs(np.stack(observed)-expected)))
        if not np.allclose(np.stack(observed),expected,atol=1e-7,rtol=1e-4):raise AssertionError('Native spectral oracle failed')
        stream.reset();output=[stream.process_frame(frame) for frame in audio.reshape(-1,hop)];stream.begin_flush()
        output.extend(stream.process_frame(np.zeros(hop,np.float32)) for _ in range(2+lookahead))
        actual=np.concatenate(output)[stream.delay_samples:stream.delay_samples+len(audio)]
        reference=enhance(original,state,torch.from_numpy(audio[None]),pad=True,atten_lim_db=attenuation_db)[0].numpy()
        waveform_error=float(np.max(abs(actual-reference)))
        if not np.allclose(actual,reference,atol=1e-7,rtol=1e-4):raise AssertionError('Native waveform oracle failed')
    stream.close()
    return {'passed':True,'seed':seed,'samples':len(audio),'spectral_max_absolute_error':spectral_error,
        'waveform_max_absolute_error':waveform_error,'absolute_tolerance':1e-7,'relative_tolerance':1e-4,
        'hop':hop,'fft':fft,'conv_lookahead':lookahead,'df_lookahead':stream.df_lookahead,
        'oracle':'Unmodified batch forward and official finite-file STFT synthesis using the same declared checkpoint/configuration'}
