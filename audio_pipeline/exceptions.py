class AudioError(ValueError):
    """Malformed or unsupported audio/configuration."""


class ModelUnavailable(RuntimeError):
    """A local neural runtime or asset is unavailable."""


class SessionClosed(RuntimeError):
    """Processing after flush or close is not permitted; reset first."""
