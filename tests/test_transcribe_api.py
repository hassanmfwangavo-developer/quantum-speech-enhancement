import os
import numpy as np
import pytest
from fastapi.testclient import TestClient
from api.main import create_app
from api.asr import Transcriber
from audio_pipeline.ingestion import wav_bytes
from audio_pipeline.exceptions import ModelUnavailable


class FakeASR:
    model_name = 'fake'
    def __init__(self, fail=None): self.calls = []; self.fail = fail
    def status(self): return {'model': 'fake', 'loaded': False, 'ready': self.fail is None}
    def transcribe(self, samples, language='auto', control=None):
        if self.fail: raise self.fail
        self.calls.append((len(samples), language))
        return {'text': f'{len(samples)} samples', 'language': 'sw', 'language_probability': .9,
                'duration_s': len(samples) / 8000}


def wav(n): return wav_bytes(np.zeros(n, np.float32))


def test_transcribe_before_and_after_same_settings():
    fake = FakeASR()
    with TestClient(create_app(transcriber=fake,model_provider=lambda:[])) as client:
        r = client.post('/api/audio/transcribe?language=sw',
                        files={'before': ('b.wav', wav(8000)), 'after': ('a.wav', wav(4000))})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body['before']['text'] == '8000 samples' and body['after']['text'] == '4000 samples'
        assert body['asr_model'] == 'fake' and body['language_setting'] == 'sw'
        assert r.headers['cache-control'] == 'no-store'
        assert fake.calls == [(8000, 'sw'), (4000, 'sw')]
        assert client.get('/api/health').json()['asr']['ready'] is True


def test_transcribe_before_only_and_validation():
    with TestClient(create_app(transcriber=FakeASR(),model_provider=lambda:[])) as client:
        r = client.post('/api/audio/transcribe', files={'before': ('b.wav', wav(800))})
        assert r.status_code == 200 and 'after' not in r.json()
        assert client.post('/api/audio/transcribe?language=fr', files={'before': ('b.wav', wav(800))}).status_code == 422
        assert client.post('/api/audio/transcribe', files={'before': ('b.wav', b'bad')}).status_code == 422
        assert client.post('/api/audio/transcribe', files={'before': ('b.wav', wav(181 * 8000))}).status_code == 422


def test_transcribe_model_missing_is_503():
    fake = FakeASR(fail=ModelUnavailable('ASR model not available offline'))
    with TestClient(create_app(transcriber=fake,model_provider=lambda:[])) as client:
        r = client.post('/api/audio/transcribe', files={'before': ('b.wav', wav(800))})
        assert r.status_code == 503
        assert client.get('/api/health').json()['asr']['ready'] is False


def test_transcriber_never_downloads_missing_model():
    status = Transcriber(model='definitely-not-a-cached-model').status()
    assert status['ready'] is False and 'not available offline' in status['detail']


@pytest.mark.skipif(not os.getenv('QUANTUM_ASR_SMOKE'), reason='set QUANTUM_ASR_SMOKE=1 to run real Whisper')
def test_real_whisper_smoke():
    asr = Transcriber(model=os.getenv('QUANTUM_ASR_MODEL', 'tiny'))
    out = asr.transcribe(np.zeros(16000, np.float32))
    assert set(out) == {'text', 'language', 'language_probability', 'duration_s'}


def test_single_file_mode_for_the_dashboard():
    fake = FakeASR()
    with TestClient(create_app(transcriber=fake, model_provider=lambda: [])) as client:
        r = client.post('/api/audio/transcribe?language=en', files={'file': ('a.wav', wav(4000))})
        assert r.status_code == 200, r.text
        assert r.json()['text'] == '4000 samples' and r.headers['cache-control'] == 'no-store'
        assert fake.calls == [(4000, 'en')]
        assert client.post('/api/audio/transcribe', files={}).status_code == 422
        both = {'file': ('a.wav', wav(800)), 'before': ('b.wav', wav(800))}
        assert client.post('/api/audio/transcribe', files=both).status_code == 422
        assert client.get('/api/asr').json()['ready'] is True


def test_auto_language_only_chooses_swahili_or_english():
    import numpy as np
    from api.asr import pick_language

    class FakeModel:
        def __init__(self, scores): self.scores = scores
        def detect_language(self, audio): return self.scores[0][0], self.scores[0][1], self.scores

    # Whisper's top guess is Persian; the app must still answer Swahili or English
    lang, p = pick_language(FakeModel([("fa", 0.37), ("sw", 0.30), ("en", 0.10)]), np.zeros(16000, np.float32))
    assert lang == "sw" and abs(p - 0.75) < 1e-9
    lang, p = pick_language(FakeModel([("yo", 0.5), ("en", 0.3), ("sw", 0.1)]), np.zeros(16000, np.float32))
    assert lang == "en" and abs(p - 0.75) < 1e-9
