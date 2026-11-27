"""Reproducible synthetic development degradations, never authentic environments."""
import audioop
import numpy as np
from scipy.signal import butter,sosfilt
from .exceptions import AudioError
from .ingestion import float_to_pcm,pcm_to_float


def noise(kind,n,sample_rate=8000,seed=42):
    if not isinstance(n,int) or not 1<=n<=4_800_000 or sample_rate not in (8000,16000,48000):
        raise AudioError("Invalid noise length/rate")
    rng=np.random.default_rng(seed); white=rng.normal(size=n)
    t=np.arange(n)/sample_rate
    if kind=='white': y=white
    elif kind=='pink':
        f=np.fft.rfftfreq(n,1/sample_rate); spectrum=np.fft.rfft(white)
        spectrum[0]=0; spectrum[1:]/=np.sqrt(f[1:]); y=np.fft.irfft(spectrum,n)
    elif kind in ('wind','traffic','crowd'):
        cutoff={'wind':180,'traffic':600,'crowd':1800}[kind]
        y=sosfilt(butter(2,cutoff,fs=sample_rate,output='sos'),white)
        y*=.6+.4*np.sin(2*np.pi*.7*t)**2
        if kind=='traffic': y+=.15*np.sin(2*np.pi*90*t)
        # Crowd is shaped modulated random noise, NOT generated human babble.
    else: raise AudioError("Noise kind must be white, pink, wind, traffic, crowd")
    return (y/max(np.sqrt(np.mean(y*y)),1e-12)).astype(np.float32)


def mix_at_snr(clean,noise_signal,snr_db):
    x=np.asarray(clean,np.float32); n=np.asarray(noise_signal,np.float32)
    if x.ndim!=1 or x.shape!=n.shape or not len(x) or not np.isfinite(snr_db) or not -40<=snr_db<=60:
        raise AudioError("SNR mixing requires equal nonempty arrays and -40..60 dB")
    if not np.isfinite(x).all() or not np.isfinite(n).all(): raise AudioError("Nonfinite mixing input")
    power=float(np.mean(x.astype(float)**2)); npower=float(np.mean(n.astype(float)**2))
    if power<=1e-15 or npower<=1e-15: raise AudioError("Cannot define SNR for silence")
    scaled=n*np.sqrt(power/(npower*10**(snr_db/10)))
    noisy=x+scaled
    common_gain=min(1.,.98/max(float(np.max(np.abs(noisy))),float(np.max(np.abs(x))),1e-12))
    return x*common_gain,noisy*common_gain,{"requested_snr_db":snr_db,"common_gain":common_gain,"noise":"synthetic or caller-supplied; source must be declared"}


def telephone_bandlimit(x,sample_rate=8000):
    return sosfilt(butter(4,[300,3400],btype='bandpass',fs=sample_rate,output='sos'),x).astype(np.float32)


def codec_roundtrip(x,codec):
    raw=float_to_pcm(x)
    if codec=='alaw': return pcm_to_float(audioop.alaw2lin(audioop.lin2alaw(raw,2),2))
    if codec=='ulaw': return pcm_to_float(audioop.ulaw2lin(audioop.lin2ulaw(raw,2),2))
    raise AudioError("Codec must be alaw or ulaw")


def packet_loss(x,loss_rate=.02,packet_ms=20,sample_rate=8000,seed=42):
    if not 0<=loss_rate<=1 or not 1<=packet_ms<=100: raise AudioError("Invalid packet loss settings")
    y=np.asarray(x,np.float32).copy(); rng=np.random.default_rng(seed)
    size=max(1,round(sample_rate*packet_ms/1000))
    for start in range(0,len(y),size):
        if rng.random()<loss_rate: y[start:start+size]=0
    return y
