"""Offline zero-phase polyphase conversion and causal stateful FIR conversion."""
from math import gcd
import numpy as np
from scipy.signal import firwin, resample_poly, upfirdn
from .exceptions import AudioError


def resample(samples, source_rate, target_rate):
    if source_rate not in (8000,16000,48000) or target_rate not in (8000,16000,48000):
        raise AudioError("Supported resampling rates: 8000, 16000, 48000")
    x = np.asarray(samples, dtype=np.float32)
    if source_rate == target_rate:
        return x.copy()
    common = gcd(source_rate, target_rate)
    return resample_poly(x, target_rate//common, source_rate//common).astype(np.float32)


class StreamingResampler:
    """Fixed-memory causal polyphase equivalent of the FIR in resample_poly.

    Unlike resample_poly, does not trim the FIR group delay. Tail zeros are
    supplied by the owning session. Phase and filter history persist per stream.
    Supported rates keep the interpolation factor <=6.
    """
    def __init__(self, source_rate, target_rate):
        if source_rate not in (8000,16000,48000) or target_rate not in (8000,16000,48000):
            raise AudioError("Unsupported streaming resampling rate")
        common = gcd(source_rate,target_rate)
        self.up, self.down = target_rate//common, source_rate//common
        maximum = max(self.up,self.down)
        self.taps = (np.array([1.0]) if maximum == 1 else firwin(20*maximum+1, 1/maximum, window=("kaiser",5.0))*self.up).astype(np.float32)
        self.delay_seconds = (len(self.taps)-1)/2/(source_rate*self.up)
        self.history_samples = (len(self.taps)-1+self.up-1)//self.up
        self.reset()

    def reset(self):
        self.state = np.zeros(self.history_samples, np.float32)
        self.phase = 0

    def process(self, samples):
        if len(samples) == 0:
            return np.empty(0, np.float32)
        x = np.asarray(samples, np.float32)
        if self.up == self.down == 1:
            return x.copy()
        # Supported rates have either up=1 or down=1. Prefixing phase zeros
        # aligns upfirdn's decimation grid; a full FIR history washes them out.
        joined = np.concatenate((self.state, x))
        segment = np.pad(joined, (self.phase, 0)) if self.phase else joined
        y = upfirdn(self.taps, segment, up=self.up, down=self.down)
        offset = (len(self.state)*self.up+self.phase+self.down-1)//self.down
        first = (-self.phase) % self.down
        count = max(0, (len(x)*self.up-first+self.down-1)//self.down)
        self.phase = (self.phase+len(x)*self.up) % self.down
        self.state[:] = joined[-len(self.state):]
        return y[offset:offset+count].copy()
