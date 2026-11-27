import numpy as np
from scipy.signal import butter, sosfilt


class Preprocessor:
    """Persistent gentle high-pass removes DC; fixed gain avoids chunk pumping."""
    def __init__(self, config):
        self.gain = 10 ** (config.gain_db / 20)
        self.sos = butter(1, config.highpass_hz, btype="highpass", fs=8000, output="sos") if config.highpass_hz else None
        self.state = np.zeros((len(self.sos),2)) if self.sos is not None else None

    def process(self, x):
        if self.sos is not None:
            x, self.state = sosfilt(self.sos, x, zi=self.state)
        return np.clip(x * self.gain,-1,32767/32768).astype(np.float32)
