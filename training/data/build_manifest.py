"""Build CSV manifests (path, source, lang, speaker, split, duration, snr_est) for the simulator.

Splits are deterministic hashes: Common Voice by speaker (client_id), everything else
by file name. So dev never shares a speaker or a noise file with train.

Examples (paths relative to --audio-root, default data/raw):
  # Common Voice Swahili: 4000 clips, up_votes>=2, down_votes==0, drop noisy clips
  python -m training.data.build_manifest cv --tsv data/raw/cv/sw/validated.tsv \
      --clips-dir data/raw/cv/sw/clips --lang sw --n 4000 --min-snr 20 \
      --out data/manifests/speech_sw.csv

  # Any folder of noise / RIR files
  python -m training.data.build_manifest dir --dir data/raw/musan/noise --source musan_noise \
      --out data/manifests/noise_musan.csv

  # Merge
  python -m training.data.build_manifest concat data/manifests/speech_*.csv \
      --out data/manifests/speech.csv
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import zlib
from pathlib import Path

import numpy as np

AUDIO_EXT = {".wav", ".flac", ".mp3", ".ogg", ".opus"}
FIELDS = ["path", "source", "lang", "speaker", "split", "duration", "snr_est", "text", "weight"]


def hash_split(key: str, dev_frac: float, salt: str = "qse") -> str:
    return "dev" if (zlib.crc32(f"{salt}:{key}".encode()) % 10000) < dev_frac * 10000 else "train"


def estimate_snr_db(path: str) -> tuple[float, float]:
    """Cheap blind SNR estimate: loud-frame energy vs quiet-frame energy (dB).
    Returns (duration_sec, snr_db). Good enough to drop obviously noisy CV clips."""
    import soundfile as sf

    x, sr = sf.read(path, dtype="float32", always_2d=False)
    if x.ndim == 2:
        x = x.mean(1)
    n = int(sr * 0.02)
    if len(x) < 4 * n:
        return len(x) / sr, 0.0
    e = np.mean(x[: len(x) // n * n].reshape(-1, n).astype(np.float64) ** 2, 1) + 1e-12
    return len(x) / sr, float(10 * np.log10(np.percentile(e, 95) / np.percentile(e, 10)))


def duration(path: str) -> float:
    import soundfile as sf

    try:
        return float(sf.info(path).duration)
    except Exception:
        return float("nan")


def rel(path: str, root: str) -> str:
    return Path(os.path.relpath(path, root)).as_posix()


def resolve_cv(tsv: str, clips_dir: str | None, lang: str) -> tuple[str, str]:
    """--tsv may be the extracted archive dir: find <...>/<lang>/validated.tsv and clips/."""
    p = Path(tsv)
    if p.is_dir():
        found = sorted(p.rglob("validated.tsv"))
        found = [f for f in found if f.parent.name == lang] or found
        if not found:
            raise SystemExit(f"no validated.tsv under {p}")
        p = found[0]
    return str(p), clips_dir or str(p.parent / "clips")


def cmd_cv(a):
    a.tsv, a.clips_dir = resolve_cv(a.tsv, a.clips_dir, a.lang)
    print(f"cv: {a.tsv}  clips: {a.clips_dir}")
    with open(a.tsv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))
    rows = [r for r in rows if int(r.get("up_votes") or 0) >= a.min_up
            and int(r.get("down_votes") or 0) <= a.max_down]
    rng = np.random.default_rng(a.seed)
    rng.shuffle(rows)
    # cap clips per speaker so a few heavy contributors don't dominate
    per_spk: dict[str, int] = {}
    out = []
    for r in rows:
        spk = r["client_id"]
        if per_spk.get(spk, 0) >= a.max_per_speaker:
            continue
        p = os.path.join(a.clips_dir, r["path"])
        if not os.path.exists(p):
            continue
        dur, snr = (estimate_snr_db(p) if a.min_snr is not None else (duration(p), float("nan")))
        if a.min_snr is not None and snr < a.min_snr:
            continue
        per_spk[spk] = per_spk.get(spk, 0) + 1
        out.append({"path": rel(p, a.audio_root), "source": f"cv_{a.lang}", "lang": a.lang,
                    "speaker": spk[:16], "split": hash_split(spk, a.dev_frac),
                    "duration": f"{dur:.2f}", "snr_est": f"{snr:.1f}",
                    "text": r.get("sentence", "")})
        if len(out) >= a.n:
            break
    write(out, a.out)


def cmd_dir(a):
    files = sorted(p for p in glob.glob(os.path.join(a.dir, "**", "*"), recursive=True)
                   if Path(p).suffix.lower() in AUDIO_EXT)
    out = [{"path": rel(p, a.audio_root), "source": a.source, "lang": "", "speaker": "",
            "split": hash_split(Path(p).name, a.dev_frac),
            "duration": f"{duration(p):.2f}", "snr_est": "", "weight": a.weight} for p in files]
    write(out, a.out)


def cmd_concat(a):
    out = []
    for p in a.inputs:
        with open(p, newline="", encoding="utf-8") as f:
            out.extend(csv.DictReader(f))
    write(out, a.out)


def write(rows: list[dict], path: str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    n_dev = sum(r.get("split") == "dev" for r in rows)
    hours = sum(float(r["duration"]) for r in rows
                if str(r.get("duration", "")) not in ("", "nan")) / 3600
    print(f"{path}: {len(rows)} rows ({len(rows) - n_dev} train / {n_dev} dev), {hours:.2f} h")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("cv", help="Common Voice validated.tsv")
    c.add_argument("--tsv", required=True, help="validated.tsv, or the extracted CV dir")
    c.add_argument("--clips-dir", default=None, help="default: clips/ next to validated.tsv")
    c.add_argument("--lang", required=True)
    c.add_argument("--n", type=int, default=4000)
    c.add_argument("--min-up", type=int, default=2)
    c.add_argument("--max-down", type=int, default=0)
    c.add_argument("--max-per-speaker", type=int, default=50)
    c.add_argument("--min-snr", type=float, default=None, help="drop clips below this blind SNR (dB)")
    c.add_argument("--seed", type=int, default=0)
    c.set_defaults(fn=cmd_cv)

    d = sub.add_parser("dir", help="folder of noise / RIR audio")
    d.add_argument("--dir", required=True)
    d.add_argument("--source", required=True)
    d.add_argument("--weight", type=float, default=1.0,
                   help="sampling weight per file in mix.py (e.g. 5 for scarce QI local noise)")
    d.set_defaults(fn=cmd_dir)

    k = sub.add_parser("concat", help="merge manifests")
    k.add_argument("inputs", nargs="+")
    k.set_defaults(fn=cmd_concat)

    for p in (c, d, k):
        p.add_argument("--out", required=True)
        p.add_argument("--audio-root", default="data/raw")
        p.add_argument("--dev-frac", type=float, default=0.05)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
