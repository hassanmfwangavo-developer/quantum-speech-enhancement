import json
import numpy as np
import pytest
import soundfile as sf
from training.eval import compare_asr as C
from training.eval.evaluate import Item


def clip(path, n=8000, seed=0):
    sf.write(path, np.random.default_rng(seed).normal(0, .05, n).astype(np.float32), 8000)
    return str(path)


class Echo:
    """Returns a fixed answer per clip length, so WER is known exactly."""
    def __init__(self, answers): self.answers = answers; self.calls = []
    def transcribe(self, x16, language):
        self.calls.append((len(x16), language)); return self.answers[len(x16)]


def test_refuses_qi_and_official_data(tmp_path):
    for locked in ('qi_test', 'qi', 'official_evaluation'):
        with pytest.raises(SystemExit, match='must not be used to choose'):
            C.assert_development_data([tmp_path / locked / 'dev.csv'])
    C.assert_development_data([tmp_path / 'sim_v1' / 'dev', None])  # dev data is fine


def test_scores_models_on_same_audio_with_paired_baseline(tmp_path):
    items = [Item('a', clip(tmp_path / 'a.wav', 8000), transcript='habari ya asubuhi', lang='sw'),
             Item('b', clip(tmp_path / 'b.wav', 4000, 1), transcript='good morning', lang='en'),
             Item('c', clip(tmp_path / 'c.wav', 6000, 2), transcript='')]  # no transcript: skipped
    good = Echo({16000: 'Habari ya asubuhi.', 8000: 'good morning'})
    bad = Echo({16000: 'habari asubuhi', 8000: ''})
    specs = [C.ModelSpec('base', 'ct2', 'x'), C.ModelSpec('cand', 'ct2', 'y', needs_language=True)]
    res = C.run(items, specs, {'base': bad, 'cand': good}, language='auto', progress=lambda *_: None)
    s = res['summary']
    assert res['n_clips'] == 2
    assert s['cand']['groups']['all']['wer'] == 0 and s['cand']['groups']['all']['cer'] == 0
    assert s['base']['groups']['all']['wer'] == pytest.approx(3 / 5)   # 1 deletion + 2 deletions
    assert s['base']['groups']['noisy:en']['empty_rate'] == 1
    lo, hi = s['cand']['groups']['all']['wer_minus_baseline_ci95']
    assert hi <= 0 and lo < 0
    assert {(n, l) for n, l in good.calls} == {(16000, 'sw'), (8000, 'en')}   # 8 kHz -> 16 kHz
    assert res['hyps'] == []                                                  # aggregates only by default
    md = C.to_markdown(res, {'created': 't', 'data': 'd', 'audio': 'noisy', 'language': 'auto',
                             'beam_size': 5, 'models': ['base', 'cand']})
    assert '| cand |' in md and 'baseline' in md


def test_needs_language_models_never_auto_detect():
    spec = C.ModelSpec('sb', 'ct2', 'x', needs_language=True)
    assert C.clip_language(Item('a', 'n'), 'auto', spec) == 'sw'
    assert C.clip_language(Item('a', 'n', lang='en'), 'auto', spec) == 'en'
    assert C.clip_language(Item('a', 'n'), 'auto', C.ModelSpec('w', 'ct2', 'x')) is None


def test_cache_is_reused_and_failed_models_reported(tmp_path):
    items = [Item('a', clip(tmp_path / 'a.wav'), transcript='moja mbili')]
    m = Echo({16000: 'moja mbili'}); cache = {}
    specs = [C.ModelSpec('m', 'ct2', 'x'), C.ModelSpec('gone', 'hf', 'y')]
    backends = {'m': m, 'gone': 'RuntimeError: not downloaded'}
    C.run(items, specs, backends, cache=cache, progress=lambda *_: None)
    res = C.run(items, specs, backends, cache=cache, progress=lambda *_: None)
    assert len(m.calls) == 1
    assert res['summary']['gone']['status'].startswith('not run')
    json.dumps(res['summary'])  # serialisable


def test_main_end_to_end_with_fake_backend(tmp_path, monkeypatch):
    d = tmp_path / 'dev'; (d / 'noisy').mkdir(parents=True)
    clip(d / 'noisy' / 'x1.wav')
    (d / 'transcripts.csv').write_text('id,transcript,keywords,lang\nx1,moja mbili tatu,,sw\n', encoding='utf-8')
    monkeypatch.setattr(C, 'load_backend', lambda spec, *a: Echo({16000: 'moja tatu'}))
    out = tmp_path / 'out'
    assert C.main(['--data', str(d), '--models', 'whisper-small', 'sunbird-51', '--out', str(out)]) == 0
    summary = json.loads((out / 'summary.json').read_text(encoding='utf-8'))
    assert summary['models']['sunbird-51']['groups']['all']['wer'] == pytest.approx(1 / 3)
    assert not (out / 'hyps.jsonl').exists()
    assert 'moja' not in (out / 'summary.md').read_text(encoding='utf-8')   # no transcripts in the report
