"""Cooperative cancellation/deadlines for bounded backend jobs."""
from dataclasses import dataclass, field
from threading import Event
from time import monotonic


class ProcessingTimeout(TimeoutError): pass
class ProcessingCancelled(RuntimeError): pass


@dataclass
class ProcessingControl:
    timeout_seconds: float
    cancelled: Event = field(default_factory=Event)
    started: float = field(default_factory=monotonic)

    def check(self):
        if self.cancelled.is_set(): raise ProcessingCancelled("Processing cancelled")
        if self.remaining <= 0: raise ProcessingTimeout("Processing deadline exceeded")

    @property
    def remaining(self): return self.timeout_seconds-(monotonic()-self.started)
