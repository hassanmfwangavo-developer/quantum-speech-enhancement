import numpy as np
from .base import Denoiser


class Passthrough(Denoiser):
    name="passthrough"
    def process_frame(self, frame):
        return frame.copy()


class DSPFallback(Passthrough):
    """Explicit non-neural, gentle fixed soft noise gate (no speech guarantee)."""
    name="dsp"
    def __init__(self):
        self.reset()
    def reset(self):
        self.level=0.0
    def process_frame(self, frame):
        level=float(np.sqrt(np.mean(frame**2)))
        target=.5 if level<.002 else 1.0
        self.level=.9*self.level+.1*target
        return frame*max(.5,self.level)
