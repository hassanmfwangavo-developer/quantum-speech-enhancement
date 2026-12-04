"""Experimental conservative frame-causal blend policy; no neural or ASR claim.

Only current/past aligned frames are consulted. Applying this policy to a file-only
enhancer does not make the complete model causal or streaming.
"""
from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class BlendPolicy:
    adaptive_snr: bool = False
    quiet_preservation: bool = False
    clean_bypass: bool = False
    normalize: bool = False
    wet: float = .8

    def __post_init__(self):
        if not math.isfinite(self.wet) or not 0 <= self.wet <= 1:
            raise ValueError('wet must be finite in0..1')


class SpeechPreservingBlend:
    sample_rate = 8000
    frame_size = 80

    def __init__(self, policy=None):
        self.policy = policy or BlendPolicy()
        self.reset()

    def reset(self):
        self.noise_power = 1e-6
        self.wet = self.policy.wet
        self.gain = 1.
        self.frames = 0

    def process(self, original, enhanced):
        x = np.asarray(original, dtype=np.float32)
        y = np.asarray(enhanced, dtype=np.float32)
        if x.ndim != 1 or not 0 < len(x) <= 80 or y.shape != x.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError('One matching finite mono frame of1..80samples is required')
        power = float(np.mean(x.astype(np.float64)**2))
        # Asymmetric minimum tracker: immediate downward adaptation, very slow upward drift.
        # No future minimum, no speech hard gate and no neural/word-safety inference.
        self.noise_power = max(1e-10, min(power, self.noise_power*1.001+1e-10))
        snr_db = 10*math.log10(max(power, 1e-12)/self.noise_power)
        level_dbfs = 10*math.log10(max(power, 1e-12))
        target = self.policy.wet
        if self.policy.adaptive_snr:
            target = min(target, float(np.clip((25-snr_db)/25, .15, self.policy.wet)))
        if self.policy.quiet_preservation and level_dbfs < -35:
            target = min(target, .2)
        if self.policy.clean_bypass and snr_db > 25:
            target = 0.
        previous = self.wet
        self.wet += (1-math.exp(-len(x)/(8000*.05)))*(target-self.wet)
        weights = np.linspace(previous, self.wet, len(x), dtype=np.float32)
        mixed = x+(y-x)*weights
        previous_gain = self.gain
        target_gain = 1.
        if self.policy.normalize and level_dbfs > -50:
            target_gain = min(10**(3/20), max(1., 10**((-24-level_dbfs)/20)))
        self.gain += (1-math.exp(-len(x)/(8000*.1)))*(target_gain-self.gain)
        mixed *= np.linspace(previous_gain, self.gain, len(x), dtype=np.float32)
        self.frames += 1
        return np.clip(mixed, -1., 32767/32768).astype(np.float32)

    def metadata(self):
        return {'policy': vars(self.policy), 'frames': self.frames, 'wet': self.wet, 'gain': self.gain,
                'noise_power': self.noise_power, 'state_size': 'constant, independent per instance',
                'activity_detection': 'Energy threshold-50dBFS guards normalization; lightweight proxy only, no speech-removing hard gate',
                'causality': 'Current/past80sample frames only; availability at frame end; model causality is separate',
                'speech_preservation': 'Experimental; requires actual ASR/quiet-speech review; no aggressive noise gate'}


def blend_file(original, enhanced, policy):
    if len(original) != len(enhanced):
        raise ValueError('Aligned signals must have exact equal lengths')
    state = SpeechPreservingBlend(policy)
    parts = [state.process(original[i:i+80], enhanced[i:i+80]) for i in range(0,len(original),80)]
    return np.concatenate(parts) if parts else np.empty(0,np.float32), state.metadata()
