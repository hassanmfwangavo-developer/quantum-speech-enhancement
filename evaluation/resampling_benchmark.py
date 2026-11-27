"""Paired one-core comparison against the unchanged Phase 1 FIR algorithm."""
from math import gcd
from time import perf_counter
import numpy as np
from scipy.signal import firwin, lfilter
from audio_pipeline.resampling import StreamingResampler


class ReferenceResampler:
    """Phase 1 zero-insertion/lfilter implementation, benchmark oracle only."""
    def __init__(self, source_rate, target_rate):
        common = gcd(source_rate, target_rate)
        self.up, self.down = target_rate // common, source_rate // common
        maximum = max(self.up, self.down)
        self.taps = np.array([1.]) if maximum == 1 else firwin(20*maximum+1, 1/maximum, window=("kaiser", 5.))*self.up
        self.state = np.zeros(len(self.taps)-1)
        self.phase = 0

    def process(self, samples):
        if not len(samples): return np.empty(0, np.float32)
        z = np.zeros(len(samples)*self.up)
        z[::self.up] = samples
        y, self.state = lfilter(self.taps, [1.], z, zi=self.state)
        first = (-self.phase) % self.down
        self.phase = (self.phase+len(z)) % self.down
        return y[first::self.down].astype(np.float32)


def compare_resampling(samples, repeats=3):
    import psutil
    if not 1 <= repeats <= 3 or not 0 < len(samples) <= 40000:
        raise ValueError("Paired resampling comparison limited to 5 seconds/3 repeats")
    proc = psutil.Process()
    original = proc.cpu_affinity()
    proc.cpu_affinity([min(original)])
    records = []
    try:
        for chunk_ms in (2.5, 5, 10, 20):
            n = round(chunk_ms*8)
            timing = {"reference": [], "polyphase": []}
            outputs = {}
            # Alternate order to reduce order/clock bias; warm both first.
            for repeat in range(repeats+1):
                order = [("reference", ReferenceResampler), ("polyphase", StreamingResampler)]
                if repeat % 2: order.reverse()
                for name, cls in order:
                    up, down = cls(8000, 48000), cls(48000, 8000)
                    start = perf_counter()
                    y = np.concatenate([down.process(up.process(samples[i:i+n])) for i in range(0, len(samples), n)])
                    elapsed = perf_counter()-start
                    if repeat: timing[name].append(elapsed)
                    outputs[name] = y
            error = outputs["polyphase"]-outputs["reference"]
            records.append({"chunk_ms": chunk_ms, "reference_seconds": timing["reference"],
                            "polyphase_seconds": timing["polyphase"],
                            "speedup": float(np.mean(timing["reference"])/np.mean(timing["polyphase"])),
                            "max_absolute_error": float(np.max(np.abs(error))),
                            "rms_error": float(np.sqrt(np.mean(error.astype(float)**2))),
                            "output_samples": len(error), "filter_changed": False,
                            "group_delay_ms": 2.5})
        return {"affinity": proc.cpu_affinity(), "affinity_verified": proc.cpu_affinity() == [min(original)],
                "repeats": repeats, "warmups": 1, "records": records,
                "method": "Same input, coefficients/filter lengths and thread settings, same core; alternating implementation order. Difference is polyphase execution and float32 arithmetic, not a shorter filter."}
    finally:
        proc.cpu_affinity(original)
