import numpy as np
from scipy.signal import spectrogram
from audio_pipeline.exceptions import AudioError


def audio_stats(x,sample_rate=8000):
    x=np.asarray(x,dtype=float)
    if not len(x): raise AudioError("Metrics require nonempty audio")
    return {"samples":len(x),"duration_seconds":len(x)/sample_rate,"rms":float(np.sqrt(np.mean(x*x))),
            "peak":float(np.max(np.abs(x))),"clipping_rate":float(np.mean(np.abs(x)>=32767/32768))}


def reference_metrics(reference,test):
    x,y=np.asarray(reference,dtype=float),np.asarray(test,dtype=float)
    if x.ndim!=1 or x.shape!=y.shape or not len(x) or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise AudioError("Reference metrics require finite, equally long, explicitly aligned mono arrays")
    power=float(x@x)
    if power<1e-12: return {"snr_db":None,"si_sdr_db":None,"reason":"silent reference"}
    err=float(np.sum((y-x)**2)); target=x*float(x@y)/power
    target_power=float(target@target); residual=float(np.sum((y-target)**2))
    # Finite floor for JSON; explicitly bounded rather than +/-Infinity.
    return {"snr_db":float(10*np.log10(power/max(err,1e-20))),
            "si_sdr_db":float(10*np.log10(max(target_power,1e-20)/max(residual,1e-20))),
            "method":"sample-aligned; no gain fitting for SNR; 1e-20 energy floor"}


def comparison_data(x,sample_rate=8000,points=400):
    # At most 400 extrema bins and a 64x120 spectrogram for frontend payloads.
    bins=np.array_split(np.asarray(x),min(points,len(x)))
    envelope={"min":[float(b.min()) for b in bins],"max":[float(b.max()) for b in bins]}
    seg=min(256,len(x)); f,t,s=spectrogram(x,fs=sample_rate,nperseg=seg,noverlap=seg//2)
    fi=np.linspace(0,len(f)-1,min(64,len(f)),dtype=int)
    ti=np.linspace(0,len(t)-1,min(120,len(t)),dtype=int)
    return {"waveform":envelope,"spectrogram":{"frequencies_hz":f[fi].tolist(),"times_seconds":t[ti].tolist(),
                "power_db":(10*np.log10(np.maximum(s[np.ix_(fi,ti)],1e-12))).tolist()},"stats":audio_stats(x,sample_rate)}
