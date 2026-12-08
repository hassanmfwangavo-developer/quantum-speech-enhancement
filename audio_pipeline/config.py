from dataclasses import dataclass
import math
from .exceptions import AudioError


@dataclass(frozen=True)
class PipelineConfig:
    model: str = "auto"
    wet: float = 0.8
    gain_db: float = 0.0
    highpass_hz: float = 40.0
    strict: bool = True
    fail_safe: bool = True
    max_seconds: float = 60.0
    stream_max_seconds: float | None = None
    timing_history_size: int = 1024
    fallback_transition_ms: float = 20.0
    max_bytes: int = 8_000_000
    max_chunk_samples: int = 8000
    model_path: str | None = None

    def __post_init__(self):
        if self.model not in {"auto", "rnnoise", "rnnoise_legacy", "deepfilter", "deepfilter_ft_v1_experimental", "deepfilter_ft_v1_streaming", "deepfilter_runb", "onnx", "passthrough", "dsp"}:
            raise AudioError("Unknown model")
        for name in ("wet", "gain_db", "highpass_hz", "max_seconds"):
            if not math.isfinite(getattr(self, name)):
                raise AudioError(f"{name} must be finite")
        if not 0 <= self.wet <= 1 or not -24 <= self.gain_db <= 12:
            raise AudioError("wet must be 0..1; gain_db must be -24..12")
        if not 0 <= self.highpass_hz <= 150 or not 0 < self.max_seconds <= 600:
            raise AudioError("highpass_hz must be 0..150; duration limit 0..600 seconds")
        if not isinstance(self.max_bytes, int) or not 44 <= self.max_bytes <= 100_000_000:
            raise AudioError("Invalid byte limit")
        if not isinstance(self.max_chunk_samples, int) or not 1 <= self.max_chunk_samples <= 8000:
            raise AudioError("Chunk limit must be 1..8000 telephone samples")
        if self.stream_max_seconds is not None and (not math.isfinite(self.stream_max_seconds) or self.stream_max_seconds <= 0):
            raise AudioError("stream_max_seconds must be positive or None for caller-managed lifetime")
        if not isinstance(self.timing_history_size, int) or not 1 <= self.timing_history_size <= 10000:
            raise AudioError("timing_history_size must be 1..10000")
        if not math.isfinite(self.fallback_transition_ms) or not 0 <= self.fallback_transition_ms <= 100:
            raise AudioError("fallback_transition_ms must be 0..100")
