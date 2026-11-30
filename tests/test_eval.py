import csv
import json

import numpy as np
import pytest
import soundfile as sf

from training.eval import evaluate as E
from training.eval import metrics as M
from training.eval.systems import parse_spec

SR = 8000


def speechlike(sec=3.0, sr=SR, seed=0):
    """Non-periodic harmonic signal with syllable envelope (unambiguous for alignment)."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(sec * sr)) / sr
    f0 = 120 + 80 * np.sin(2 * np.pi * 0.7 * t) + 30 * np.sin(2 * np.pi * 1.9 * t)
    ph = 2 * np.pi * np.cumsum(f0) / sr
    env = np.clip(np.sin(2 * np.pi * 2.3 * t) + 0.3 * np.sin(2 * np.pi * 5.1 * t), 0, None)
    x = sum(np.sin(k * ph) / k for k in range(1, 20) if k * 200 < sr / 2) * env
    return (0.2 * x + 1e-4 * rng.standard_normal(len(t))).astype(np.float32)


def lag_of(y, x, max_lag=400):
    c = [np.dot(y[max_lag + l: len(x) - max_lag + l], x[max_lag: len(x) - max_lag])
         for l in range(-max_lag, max_lag + 1)]
    return int(np.argmax(c)) - max_lag


# ------------------------------------------------------------------ text metrics
def test_normalize_text_swahili():
    assert M.normalize_text("Habari, Ng'ombe!  “Juma”") == "habari ng'ombe juma"


def test_word_errors_known_case():
    # ref 4 words; hyp: 1 substitution + 1 deletion
    assert M.word_errors("juma alilipa elfu tano", "juma alipa elfu") == (2, 4)
    assert M.word_errors("A b", "a, B.") == (0, 2)


def test_keywords():
    kws = M.parse_keywords("Juma | 5000/elfu tano | Kariakoo")
    assert kws == [["juma"], ["5000", "elfu tano"], ["kariakoo"]]
    assert M.keyword_hits(kws, "Juma alilipa elfu tano jana") == 2
    assert M.keyword_hits(kws, "jumanne") == 0          # whole words only


# ------------------------------------------------------------------ signal metrics
def test_signal_metrics_rank_correctly():
    x = speechlike()
    n = 0.05 * np.random.default_rng(1).standard_normal(len(x)).astype(np.float32)
    assert M.si_sdr(x, x) > 60
    assert M.si_sdr(x, x + n) > M.si_sdr(x, x + 4 * n)
    assert M.pesq_nb(x, x + n) > M.pesq_nb(x, x + 4 * n)
    assert M.stoi(x, x + n) > M.stoi(x, x + 4 * n)


# ------------------------------------------------------------------ systems
@pytest.mark.parametrize("spec", ["raw", "rnnoise", "df3", "df3:atten=15"])
def test_system_keeps_length_and_alignment(spec):
    s = parse_spec(spec)
    x = speechlike(3.0)
    y = s(x)
    assert len(y) == len(x) and y.dtype == np.float32
    assert abs(lag_of(y, x)) <= 2, f"{s.name} misaligned"
    assert abs(M.output_lag(x, y)) <= 2


def test_lookahead0_without_finetuning_delays_output_by_two_frames():
    """Known behaviour (finding, 30 Nov): DF3's deep-filter taps were trained centred on
    lookahead 2. With lookahead 0 and NO fine-tuning the output lags by 2 hops (20 ms),
    so effective latency stays ~40 ms. Fine-tuning must remove this lag; the harness
    reports it as output_lag_ms / effective_latency_ms."""
    s = parse_spec("df3:la0=1")
    x = speechlike(3.0)
    y = s(x)
    assert len(y) == len(x)
    assert M.output_lag(x, y) == pytest.approx(160, abs=3)        # 20 ms @ 8 kHz


def test_output_lag_metric():
    x = speechlike(2.0)
    assert M.output_lag(x, np.roll(x, 37)) == 37
    assert M.output_lag(x, x) == 0


def test_system_names():
    assert parse_spec("df3:atten=15").name == "df3_atten15"
    assert parse_spec("df3:la0=1").latency_ms == 20.0
    assert parse_spec("df3").latency_ms == 40.0
    with pytest.raises(ValueError):
        parse_spec("df")


# ------------------------------------------------------------------ end to end
class FakeASR:
    def transcribe(self, x, language=None):
        return "juma alilipa elfu"


def make_set(d, n=3):
    (d / "noisy").mkdir(parents=True)
    (d / "clean").mkdir()
    rows = []
    for i in range(n):
        c = speechlike(2.0, seed=i)
        sf.write(d / "clean" / f"c{i}.wav", c, SR, subtype="PCM_16")
        sf.write(d / "noisy" / f"c{i}.wav", c + 0.05 * np.random.default_rng(i).standard_normal(len(c)),
                 SR, subtype="PCM_16")
        rows.append({"id": f"c{i}", "transcript": "Juma alilipa elfu tano", "keywords": "Juma|5000/elfu tano",
                     "lang": "sw"})
    with open(d / "transcripts.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def test_evaluate_rows_summary_and_checks(tmp_path):
    make_set(tmp_path)
    items = E.items_from_dir(tmp_path)
    assert len(items) == 3 and items[0].clean and items[0].keywords and items[0].lang == "sw"
    systems = [parse_spec("raw"), parse_spec("rnnoise")]
    rows = E.evaluate(items, systems, FakeASR(), safety=True, log=lambda *_: None)
    assert len(rows) == 3 * 2 * 2                        # items x systems x (noisy, clean)
    s = E.summarize(rows, systems)
    assert s["raw"]["noisy"]["wer_pct"] == pytest.approx(25.0)    # 1 deletion / 4 words
    assert s["raw"]["noisy"]["wer_capped_pct"] == pytest.approx(25.0)
    assert s["raw"]["noisy"]["n_hallucination"] == 0
    assert s["raw"]["noisy"]["keyword_acc_pct"] == pytest.approx(50.0)
    assert s["raw"]["clean"]["pesq_nb"] > s["raw"]["noisy"]["pesq_nb"]
    chk = E.compare_to_raw(s)["rnnoise"]
    assert {"wer_rel_reduction_pct", "safety_wer_delta_pp", "keyword_gain_pp", "rtf",
            "effective_latency_ms"} <= set(chk)
    assert chk["effective_latency_ms"]["pass"]            # 20 ms, no output lag


class LoopingASR:
    """Raw audio -> hallucination loop; anything else -> perfect transcript."""
    def transcribe(self, x, language=None):
        return "please " * 40 if getattr(self, "raw_next", True) else "juma alilipa elfu tano"


def test_capped_wer_ignores_hallucination_blowup(tmp_path):
    make_set(tmp_path, n=2)
    items = E.items_from_dir(tmp_path)
    rows = E.evaluate(items, [parse_spec("raw")], LoopingASR(), log=lambda *_: None)
    s = E.summarize(rows, [parse_spec("raw")])["raw"]["noisy"]
    assert s["wer_pct"] > 900 and s["wer_capped_pct"] == pytest.approx(100.0)
    assert s["n_hallucination"] == 2


def test_cli_private_writes_only_aggregates(tmp_path):
    make_set(tmp_path / "set")
    out = tmp_path / "res" / "private"
    E.main(["--data", str(tmp_path / "set"), "--asr", "none", "--systems", "raw", "rnnoise",
            "--private", "--save-audio", "--out", str(out)])
    assert {p.name for p in out.iterdir()} == {"summary.json", "summary.md"}
    j = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert j["meta"]["data"] == "private" and "c0" not in json.dumps(j)
    assert (tmp_path / "res" / "run_log.csv").exists()


def test_cli_manifest_and_save_audio(tmp_path):
    make_set(tmp_path / "set")
    man = tmp_path / "set" / "m.csv"
    with open(man, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "noisy", "clean", "transcript", "keywords", "lang"])
        w.writerow(["a", "noisy/c0.wav", "clean/c0.wav", "", "", ""])
        w.writerow(["b", "noisy/c1.wav", "", "", "", ""])        # no reference: still processed
    out = tmp_path / "res" / "m"
    E.main(["--manifest", str(man), "--asr", "none", "--systems", "raw", "--save-audio", "--out", str(out)])
    assert (out / "audio" / "raw" / "noisy" / "a.wav").exists()
    rows = list(csv.DictReader(open(out / "per_clip.csv")))
    assert len(rows) == 2 and rows[0]["pesq_nb"] and not rows[1].get("pesq_nb")
