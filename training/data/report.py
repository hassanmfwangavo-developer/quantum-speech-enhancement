"""Phase 1 data check: run after building manifests, before generating pairs or training.

    python -m training.data.report --manifests data/manifests --audio-root data/raw \
        --eval data/qi --out data/report.md

Checks (FAIL = exit code 1, fix before training):
  FAIL  speaker appears in both train and dev        (dev would not be "unseen speakers")
  FAIL  same file in both train and dev
  FAIL  an evaluation clip (QI test/dev) is byte-identical to a training file (leakage)
  FAIL  > 1% of manifest files missing on disk
  WARN  audio problems in a sample: unreadable, clipped, near-silent, unexpected sample rate
  INFO  hours per split / source / language, speakers, disk usage
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

AUDIO_EXT = {".wav", ".flac", ".mp3", ".ogg", ".opus"}


def sha1(path: str, cap: int | None = None) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
            if cap and f.tell() >= cap:
                break
    return h.hexdigest()


def audio_qc(path: str) -> dict:
    import soundfile as sf

    try:
        x, sr = sf.read(path, dtype="float32", always_2d=True)
    except Exception as e:
        return {"error": str(e)[:80]}
    m = x.mean(1)
    rms_db = 20 * np.log10(np.sqrt(np.mean(m ** 2)) + 1e-10)
    return {"sr": sr, "channels": x.shape[1], "dur": len(m) / sr,
            "clipped": float(np.mean(np.abs(x) >= 0.999)) > 0.001, "silent": rms_db < -55, "rms_db": rms_db}


def read_rows(p: Path) -> list[dict]:
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def resolve(path: str, root: str) -> str:
    return path if os.path.isabs(path) else os.path.join(root, path)


def dir_size(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifests", required=True, help="dir of manifest CSVs, or one CSV")
    ap.add_argument("--audio-root", default="data/raw")
    ap.add_argument("--eval", nargs="*", default=[], help="evaluation clip dirs/manifests (leakage check)")
    ap.add_argument("--sample", type=int, default=300, help="audio files QC'd per manifest (0 = all)")
    ap.add_argument("--expect-sr", type=int, nargs="*", default=[8000, 16000, 22050, 32000, 44100, 48000])
    ap.add_argument("--out", default="data/report.md")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    mp = Path(a.manifests)
    # combined manifests (speech.csv / noise.csv / rir.csv) are what mix.py reads; prefer them
    files = [mp] if mp.is_file() else sorted(mp.glob("*.csv"))
    combined = [f for f in files if f.stem in ("speech", "noise", "rir")]
    files = combined or files
    L, fails, warns = [f"# Data report", "", f"audio root: `{a.audio_root}`", ""], [], []
    rng = random.Random(a.seed)
    all_train_paths = []

    for mf in files:
        rows = read_rows(mf)
        L += [f"## {mf.name}  ({len(rows)} files)", ""]
        if not rows:
            warns.append(f"{mf.name}: empty")
            continue
        missing = [r for r in rows if not os.path.exists(resolve(r["path"], a.audio_root))]
        if len(missing) > 0.01 * len(rows):
            fails.append(f"{mf.name}: {len(missing)} of {len(rows)} files missing (e.g. {missing[0]['path']})")
        elif missing:
            warns.append(f"{mf.name}: {len(missing)} files missing")

        dur = lambda r: float(r["duration"]) if r.get("duration") not in (None, "", "nan") else 0.0
        by = defaultdict(lambda: [0, 0.0])
        for r in rows:
            for key in (("split", r.get("split", "?")), ("source", r.get("source", "?")), ("lang", r.get("lang") or "-")):
                by[key][0] += 1
                by[key][1] += dur(r)
        L += ["| group | value | files | hours |", "|---|---|---|---|"]
        for (g, v), (n, s) in sorted(by.items()):
            L.append(f"| {g} | {v} | {n} | {s / 3600:.2f} |")
        L.append("")

        spk = defaultdict(set)
        for r in rows:
            if r.get("speaker"):
                spk[r.get("split")].add(r["speaker"])
        if spk:
            ov = spk.get("train", set()) & spk.get("dev", set())
            L.append(f"speakers: train {len(spk.get('train', ()))}, dev {len(spk.get('dev', ()))}, overlap {len(ov)}")
            if ov:
                fails.append(f"{mf.name}: {len(ov)} speakers in both train and dev")
            top = Counter(r["speaker"] for r in rows if r.get("speaker")).most_common(1)
            if top and top[0][1] > 0.05 * len(rows):
                warns.append(f"{mf.name}: one speaker has {top[0][1]} clips (>5%)")
        both = {r["path"] for r in rows if r.get("split") == "train"} & {r["path"] for r in rows if r.get("split") == "dev"}
        if both:
            fails.append(f"{mf.name}: {len(both)} files in both train and dev")
        if any(r.get("weight") not in (None, "", "1", "1.0") for r in rows):
            w = Counter(r.get("source") for r in rows if r.get("weight") not in (None, "", "1", "1.0"))
            L.append(f"weighted sources: {dict(w)}")

        present = [r for r in rows if r not in missing]
        sample = present if a.sample == 0 or len(present) <= a.sample else rng.sample(present, a.sample)
        qc = [audio_qc(resolve(r["path"], a.audio_root)) for r in sample]
        ok = [q for q in qc if "error" not in q]
        bad = len(qc) - len(ok)
        srs = Counter(q["sr"] for q in ok)
        clipped = sum(q["clipped"] for q in ok)
        silent = sum(q["silent"] for q in ok)
        durs = [q["dur"] for q in ok]
        L += ["", f"audio QC on {len(qc)} files: sample rates {dict(srs)}, "
                  f"channels {dict(Counter(q['channels'] for q in ok))}, "
                  f"duration {min(durs, default=0):.1f}-{max(durs, default=0):.1f} s "
                  f"(median {np.median(durs) if durs else 0:.1f}), "
                  f"clipped {clipped}, near-silent {silent}, unreadable {bad}", ""]
        if bad:
            warns.append(f"{mf.name}: {bad} unreadable files in sample")
        if ok and clipped > 0.05 * len(ok):
            warns.append(f"{mf.name}: {clipped}/{len(ok)} sampled files clipped")
        if ok and silent > 0.05 * len(ok):
            warns.append(f"{mf.name}: {silent}/{len(ok)} sampled files near-silent")
        odd = [s for s in srs if s not in a.expect_sr]
        if odd:
            warns.append(f"{mf.name}: unexpected sample rates {odd}")
        all_train_paths += [resolve(r["path"], a.audio_root) for r in present]

    # leakage: evaluation clips must not be byte-identical to any training/dev source file
    if a.eval:
        ev = []
        for e in a.eval:
            p = Path(e)
            if p.is_dir():
                ev += [str(f) for f in p.rglob("*") if f.suffix.lower() in AUDIO_EXT]
            elif p.suffix == ".csv":
                for r in read_rows(p):
                    for k in ("noisy", "clean"):
                        if r.get(k):
                            ev.append(str(p.parent / r[k]))
        ev_h = {sha1(f): f for f in ev if os.path.exists(f)}
        sizes = {os.path.getsize(f) for f in ev_h.values()}
        leaks = [f for f in all_train_paths if os.path.getsize(f) in sizes and sha1(f) in ev_h]
        L += ["## Leakage check", "", f"{len(ev_h)} evaluation clips vs {len(all_train_paths)} source files: "
                                      f"{len(leaks)} identical", ""]
        if leaks:
            fails.append(f"LEAKAGE: {len(leaks)} evaluation clips found in training sources (e.g. {leaks[0]})")
    else:
        warns.append("no --eval given: leakage check against QI clips skipped")

    root = Path(a.audio_root)
    if root.exists():
        L += ["## Disk usage", "", "| dir | GB |", "|---|---|"]
        for d in sorted(p for p in root.iterdir() if p.is_dir()):
            L.append(f"| {d.name} | {dir_size(d) / 2**30:.2f} |")
        L.append("")

    L += ["## Verdict", ""] + [f"- **FAIL** {x}" for x in fails] + [f"- WARN {x}" for x in warns]
    if not fails and not warns:
        L.append("- all checks passed")
    L.append("")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    print(f"written: {a.out}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
