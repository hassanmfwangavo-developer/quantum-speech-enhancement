"""Import DeepFilterNet 0.5.6 on modern torchaudio.

df/io.py does `from torchaudio.backend.common import AudioMetaData`, a module removed in
torchaudio >= 2.2 (Colab ships much newer). It's only a type annotation there, so we
register a stub module before importing `df`. Import this module before any `df` import:

    from training.finetune import df_compat  # noqa: F401
    from df.enhance import init_df
"""
import sys
import types

try:
    import torchaudio.backend.common  # noqa: F401
except Exception:
    import torchaudio

    class AudioMetaData:  # minimal stand-in; we never use df.io loading (soundfile instead)
        def __init__(self, sample_rate=0, num_frames=0, num_channels=0, *a, **k):
            self.sample_rate, self.num_frames, self.num_channels = sample_rate, num_frames, num_channels

    backend = types.ModuleType("torchaudio.backend")
    common = types.ModuleType("torchaudio.backend.common")
    common.AudioMetaData = AudioMetaData
    backend.common = common
    sys.modules["torchaudio.backend"] = backend
    sys.modules["torchaudio.backend.common"] = common
    torchaudio.backend = backend
    if not hasattr(torchaudio, "info"):  # df.io references ta.info at call time only
        torchaudio.info = None
