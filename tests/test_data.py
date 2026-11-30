"""Phase 1 tests: streaming extraction (incl. resume after a dropped connection),
deterministic sampling, CV/MDC flow on a fake archive, QI noise intake, weights, report."""
import csv
import io
import shutil
import tarfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from training.data import build_manifest as BM
from training.data import download as D
from training.data import report as R


def _wav_bytes(sec=1.0, sr=16000, seed=0, amp=0.1):
    b = io.BytesIO()
    sf.write(b, (amp * np.random.default_rng(seed).standard_normal(int(sec * sr))).astype(np.float32),
             sr, format="WAV", subtype="PCM_16")
    return b.getvalue()


def _add(tf, name, data: bytes):
    ti = tarfile.TarInfo(name)
    ti.size = len(data)
    tf.addfile(ti, io.BytesIO(data))


def fake_cv_archive(path: Path, n=40):
    """Mimics a CV archive: cv-corpus-27.0/sw/{validated.tsv, clips/*.mp3}. Clip payloads are
    WAV bytes with .mp3 names (libsndfile sniffs the content), enough for the pipeline."""
    rows = ["client_id\tpath\tsentence\tup_votes\tdown_votes\tlocale"]
    with tarfile.open(path, "w:gz") as tf:
        for i in range(n):
            name = f"common_voice_sw_{i:05d}.mp3"
            _add(tf, f"cv-corpus-27.0/sw/clips/{name}", _wav_bytes(1.0, 16000, i))
            rows.append(f"spk{i % 8}\t{name}\tsentensi namba {i}\t{2 + i % 3}\t{int(i % 10 == 0)}\tsw")
        _add(tf, "cv-corpus-27.0/sw/validated.tsv", "\n".join(rows).encode())
        _add(tf, "cv-corpus-27.0/sw/other.txt", b"skip me")


class FlakyFile:
    """File-like that raises a connection error once, mid-stream."""
    def __init__(self, path, fail_at):
        self.f, self.fail_at, self.failed = open(path, "rb"), fail_at, False

    def readinto(self, b):
        if not self.failed and self.f.tell() >= self.fail_at:
            self.failed = True
            raise ConnectionError("simulated drop")
        return self.f.readinto(b)

    def seek(self, p):
        self.f.seek(p)

    def close(self):
        self.f.close()


def test_noise_category_parsing():
    assert D.noise_category("x/door_Freesound_validated_145210_10.wav") == "door"
    assert D.noise_category("squeak_squeakyChair_Freesound_validated_1_0.wav") == "squeak_squeakyChair"
    assert D.noise_category("Traffic_AudioSet_00123.wav") == "Traffic"


def test_keep_by_hash_is_deterministic_and_proportional():
    names = [f"clip_{i}.mp3" for i in range(20000)]
    kept = [n for n in names if D.keep_by_hash(n, 0.1)]
    assert 0.09 < len(kept) / len(names) < 0.11
    assert kept == [n for n in names if D.keep_by_hash("some/dir/" + n, 0.1)]   # basename only
    assert all(D.keep_by_hash(n, 1.0) for n in names[:10])


def test_stream_extract_filters_and_stops_early(tmp_path):
    arc = tmp_path / "a.tar.gz"
    fake_cv_archive(arc, n=30)
    n, _ = D.stream_extract_tar(lambda: str(arc), tmp_path / "x", "r|gz",
                                lambda m: m.endswith((".tsv", ".mp3")), max_files=5)
    clips = list((tmp_path / "x").rglob("*.mp3"))
    assert len(clips) == 5 and not list((tmp_path / "x").rglob("*.txt"))


def test_resumable_stream_survives_connection_drop(tmp_path, monkeypatch):
    arc = tmp_path / "a.tar.gz"
    fake_cv_archive(arc, n=30)
    opened = []
    real_open = D.ResumableStream._open

    def flaky_open(self):
        real_open(self)
        if not opened:                              # first connection drops half-way
            self._r.close()
            self._r = FlakyFile(str(arc), fail_at=arc.stat().st_size // 2)
            self._r.seek(self.pos)
        opened.append(self.pos)

    monkeypatch.setattr(D.ResumableStream, "_open", flaky_open)
    monkeypatch.setattr(D.time, "sleep", lambda s: None)
    n, _ = D.stream_extract_tar(lambda: str(arc), tmp_path / "x", "r|gz", lambda m: True)
    assert len(opened) == 2 and opened[1] > 0       # reconnected and resumed mid-stream
    assert len(list((tmp_path / "x").rglob("*.mp3"))) == 30


class EarlyCloseFile(FlakyFile):
    """Server closes the connection cleanly mid-stream: readinto returns 0, no exception
    (what happened at 13.3 of 21.4 GB on the real Common Voice download)."""
    def readinto(self, b):
        if not self.failed and self.f.tell() >= self.fail_at:
            self.failed = True
            return 0
        return self.f.readinto(b)


def test_resumable_stream_treats_early_clean_close_as_drop(tmp_path, monkeypatch):
    arc = tmp_path / "a.tar.gz"
    fake_cv_archive(arc, n=90)                    # > 1 MB read buffer, so the close lands mid-stream
    factory_calls, connects = [], []
    real_connect = D.ResumableStream._connect

    def connect(self, url):
        real_connect(self, url)
        if not connects:                            # first connection closes half-way, no error
            self._r.close()
            self._r = EarlyCloseFile(url, fail_at=arc.stat().st_size // 2)
            self._r.seek(self.pos)
        connects.append(self.pos)

    def factory():
        factory_calls.append(1)
        return str(arc)

    monkeypatch.setattr(D.ResumableStream, "_connect", connect)
    monkeypatch.setattr(D.time, "sleep", lambda s: None)
    D.stream_extract_tar(factory, tmp_path / "x", "r|gz", lambda m: True)
    assert len(connects) == 2 and connects[1] > 0          # resumed mid-stream
    assert len(factory_calls) == 1                         # reused the link: no extra MDC download
    assert len(list((tmp_path / "x").rglob("*.mp3"))) == 90


def test_mdc_flow_on_local_archive_then_manifest(tmp_path, monkeypatch):
    arc = tmp_path / "cv.tar.gz"
    fake_cv_archive(arc, n=40)
    monkeypatch.setattr(D, "mdc_request", lambda path, key, method="GET": {
        "name": "Common Voice Scripted Speech 27.0 - Swahili", "sizeBytes": 40 * 38000,
        "licenseAbbreviation": "CC0-1.0", "isPaid": False})
    out = tmp_path / "data" / "raw" / "cv" / "sw"
    D.main(["mdc", "--dataset", "x", "--archive", str(arc), "--keep-frac", "0.5", "--out", str(out)])
    clips = list(out.rglob("*.mp3"))
    assert 10 < len(clips) < 30 and list(out.rglob("validated.tsv"))
    assert (out / ".complete").exists()                   # notebook uses this to skip re-download
    src = list(csv.DictReader(open(tmp_path / "data" / "sources.csv")))
    assert src[0]["license"] == "CC0-1.0"

    # build_manifest finds validated.tsv + clips/ from the archive root; missing clips skipped
    man = tmp_path / "speech.csv"
    BM.main(["cv", "--tsv", str(out), "--lang", "sw", "--n", "100", "--audio-root", str(tmp_path / "data/raw"),
             "--out", str(man)])
    rows = list(csv.DictReader(open(man, encoding="utf-8")))
    assert rows and len(rows) <= len(clips)
    assert all(r["text"].startswith("sentensi") for r in rows)
    assert all(int(r["path"].split("_")[-1][:5]) % 10 != 0 for r in rows)    # down-voted dropped


def test_mdc_refuses_paid(tmp_path, monkeypatch):
    monkeypatch.setattr(D, "mdc_request", lambda *a, **k: {"name": "Sheng", "sizeBytes": 1, "isPaid": True})
    with pytest.raises(SystemExit, match="paid"):
        D.main(["mdc", "--dataset", "x", "--archive", "a.tar.gz", "--out", str(tmp_path)])


def test_local_noise_intake(tmp_path):
    src = tmp_path / "qi"
    src.mkdir()
    sf.write(src / "market.wav", np.random.default_rng(0).standard_normal((44100 * 25, 2)).astype(np.float32) * 0.1,
             44100)                                                     # 25 s stereo 44.1 kHz
    sf.write(src / "silence.wav", np.zeros(16000 * 12, np.float32), 16000)
    (src / "notes.txt").write_text("not audio")
    out = tmp_path / "raw" / "qi_noise"
    D.main(["local", "--src", str(src), "--out", str(out)])
    segs = sorted(out.glob("*.wav"))
    assert [s.name for s in segs] == ["market_000.wav", "market_001.wav", "market_002.wav"]  # 10+10+5 s
    info = sf.info(segs[0])
    assert info.samplerate == 16000 and info.channels == 1


def test_noise_weights_change_sampling(tmp_path):
    from training.simulate import mix
    man = tmp_path / "noise.csv"
    BM.write([{"path": "a.wav", "source": "musan", "split": "train", "weight": 1},
              {"path": "b.wav", "source": "qi_local", "split": "train", "weight": 9}], str(man))
    mix._STATE.clear()
    mix._STATE.update(noise=mix.read_manifest(man, "train"))
    w = np.array([float(r.get("weight") or 1) for r in mix._STATE["noise"]])
    p = w / w.sum()
    picks = np.random.default_rng(0).choice(2, size=5000, p=p)
    assert 0.87 < picks.mean() < 0.93


def test_report_flags_speaker_overlap_and_leakage(tmp_path):
    raw = tmp_path / "raw"
    (raw / "s").mkdir(parents=True)
    for i in range(4):
        (raw / "s" / f"u{i}.wav").write_bytes(_wav_bytes(1.0, 16000, i))
    man = tmp_path / "man"
    man.mkdir()
    BM.write([{"path": f"s/u{i}.wav", "source": "cv_sw", "lang": "sw", "speaker": "same" if i < 2 else f"p{i}",
               "split": "train" if i % 2 == 0 else "dev", "duration": "1.0"} for i in range(4)],
             str(man / "speech.csv"))
    ev = tmp_path / "qi" / "noisy"
    ev.mkdir(parents=True)
    shutil.copy(raw / "s" / "u3.wav", ev / "qi_001.wav")              # a test clip leaked into training
    rc = R.main(["--manifests", str(man), "--audio-root", str(raw), "--eval", str(tmp_path / "qi"),
                 "--out", str(tmp_path / "report.md")])
    txt = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert rc == 1
    assert "speakers in both train and dev" in txt and "LEAKAGE" in txt


def test_report_passes_clean_data(tmp_path):
    raw = tmp_path / "raw"
    (raw / "n").mkdir(parents=True)
    for i in range(3):
        (raw / "n" / f"n{i}.wav").write_bytes(_wav_bytes(2.0, 16000, i))
    man = tmp_path / "man"
    man.mkdir()
    BM.main(["dir", "--dir", str(raw / "n"), "--source", "musan", "--audio-root", str(raw),
             "--out", str(man / "noise.csv")])
    (tmp_path / "qi").mkdir()
    rc = R.main(["--manifests", str(man), "--audio-root", str(raw), "--eval", str(tmp_path / "qi"),
                 "--out", str(tmp_path / "r.md")])
    assert rc == 0
