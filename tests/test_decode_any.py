"""Any-format decoding for uploads the browser can't decode (AMR, 3GP, G.711, WMA, ...)."""
import io
import wave

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from api.main import create_app
from audio_pipeline.decode_any import decode_to_8k
from audio_pipeline.exceptions import AudioError


def tone(sr, sec=1.0, ch=1):
    t = np.arange(int(sr * sec)) / sr
    x = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    return np.stack([x, x], 1) if ch == 2 else x


def soundfile_bytes(sr, fmt, subtype, ch=1):
    buf = io.BytesIO()
    sf.write(buf, tone(sr, ch=ch), sr, format=fmt, subtype=subtype)
    return buf.getvalue()


def ffmpeg_bytes(fmt, codec, sr, bit_rate=32000):
    av = pytest.importorskip("av")
    try:
        av.codec.Codec(codec, "w")
    except Exception:
        pytest.skip(f"{codec} encoder not in this FFmpeg build")
    buf = io.BytesIO()
    with av.open(buf, "w", format=fmt) as c:
        s = c.add_stream(codec, rate=sr)
        s.layout, s.bit_rate = "mono", bit_rate
        frame = av.AudioFrame.from_ndarray((tone(sr) * 32767).astype(np.int16)[None], format="s16", layout="mono")
        frame.sample_rate = sr
        for p in [*s.encode(frame), *s.encode(None)]:
            c.mux(p)
    return buf.getvalue()


@pytest.mark.parametrize("fmt,subtype,sr,ch", [
    ("WAV", "ULAW", 8000, 1), ("WAV", "ALAW", 8000, 1), ("WAV", "GSM610", 8000, 1), ("WAV", "IMA_ADPCM", 8000, 1),
    ("WAV", "PCM_24", 48000, 2), ("WAV", "DOUBLE", 16000, 1), ("AU", "ULAW", 8000, 1), ("FLAC", "PCM_16", 44100, 2),
    ("OGG", "VORBIS", 22050, 1), ("AIFF", "PCM_16", 16000, 1),
])
def test_libsndfile_formats_become_8k_mono(fmt, subtype, sr, ch):
    x, decoder = decode_to_8k(soundfile_bytes(sr, fmt, subtype, ch))
    lossy = subtype in ("VORBIS", "GSM610")             # lossy codecs pad whole frames
    assert x.dtype == np.float32 and x.ndim == 1 and abs(len(x) - 8000) <= (800 if lossy else 80)
    assert 0.15 < np.abs(x).max() <= 1.0 and decoder in ("ffmpeg", "libsndfile")


@pytest.mark.parametrize("fmt,codec,sr,bit_rate", [
    ("amr", "libopencore_amrnb", 8000, 12200), ("3gp", "libopencore_amrnb", 8000, 12200), ("ipod", "aac", 16000, 32000),
    ("asf", "wmav2", 16000, 32000), ("ogg", "libopus", 48000, 32000), ("mp3", "libmp3lame", 16000, 32000),
])
def test_ffmpeg_only_formats_become_8k_mono(fmt, codec, sr, bit_rate):
    x, decoder = decode_to_8k(ffmpeg_bytes(fmt, codec, sr, bit_rate))
    # lossy codecs add encoder priming/padding (AAC: 1024 samples at the input rate): allow 0.1 s
    assert decoder == "ffmpeg" and abs(len(x) - 8000) <= 800 and np.abs(x).max() > 0.1


def test_headerless_g711_needs_and_uses_the_file_name():
    raw = ffmpeg_bytes("mulaw", "pcm_mulaw", 8000)
    x, _ = decode_to_8k(raw, filename="call.ulaw")
    assert len(x) == 8000 and np.abs(x).max() > 0.25


def test_garbage_and_overlong_audio_are_rejected():
    with pytest.raises(AudioError):
        decode_to_8k(b"%PDF-1.7 not audio at all" * 40)
    with pytest.raises(AudioError, match="longer than"):
        decode_to_8k(soundfile_bytes(8000, "WAV", "PCM_16"), max_seconds=0.5)


def test_convert_endpoint_returns_8k_mono_pcm16_wav():
    with TestClient(create_app(model_provider=lambda: [])) as client:
        r = client.post("/api/audio/convert", files={"file": ("call.au", soundfile_bytes(8000, "AU", "ULAW"))})
        assert r.status_code == 200 and r.headers["content-type"] == "audio/wav"
        assert r.headers["x-audio-decoder"] in ("ffmpeg", "libsndfile")
        with wave.open(io.BytesIO(r.content)) as w:
            assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1, 2, 8000)
            assert abs(w.getnframes() - 8000) <= 80
        bad = client.post("/api/audio/convert", files={"file": ("notes.pdf", b"%PDF-1.7" * 100)})
        assert bad.status_code == 422
