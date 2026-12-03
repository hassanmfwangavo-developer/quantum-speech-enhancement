"""Draft reference transcripts for a test set with Whisper, for a human to correct.

Step 1 (draft): transcribe every clip in a manifest and write a review CSV
    python -m training.eval.draft_transcripts draft --manifest qi_test/qi_test.csv

    -> qi_test/qi_test_draft.csv     one row per clip: transcript, lang, keywords, reviewed=no
    -> qi_test/qi_test_segments.csv  the same text with timestamps, to find places in the audio

Step 2 (human): listen to each clip and correct the draft row. Write exactly what is said
(numbers as spoken, e.g. "elfu tano"), set `lang` (sw / en / mixed), optionally add key details
in `keywords` ("elfu tano/5000|Mwenge"), then set `reviewed` to yes.

Step 3 (finalize): copy reviewed rows into the test manifest used by evaluate.py
    python -m training.eval.draft_transcripts finalize --manifest qi_test/qi_test.csv

finalize refuses to run while any row is still reviewed=no, so an uncorrected draft never
becomes a reference.

Why the draft uses a different model (default `medium`) from the evaluation ASR (large-v3):
any draft error you miss would match what that model hears in the RAW audio. That makes raw
look better than the enhancers, and it would bias the evaluator model most of all.

Privacy: runs locally on CPU. Output stays next to the manifest (keep that folder out of git).
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.signal import resample_poly

from .evaluate import load_wav_8k

MANIFEST_FIELDS = ["id", "noisy", "clean", "transcript", "keywords", "lang"]
DRAFT_FIELDS = MANIFEST_FIELDS + ["reviewed", "duration_s", "draft_model", "detected_lang", "lang_prob"]

# transcriber(x16k, language|None) -> (segments [(start_s, end_s, text)], detected_lang, lang_prob)
Transcriber = Callable[[np.ndarray, "str | None"], "tuple[list[tuple[float, float, str]], str, float]"]


def whisper_transcriber(model: str = "medium", device: str = "cpu", compute_type: str = "int8") -> Transcriber:
    from faster_whisper import WhisperModel
    m = WhisperModel(model, device=device, compute_type=compute_type)

    def run(x16, language):
        segs, info = m.transcribe(x16, language=language, beam_size=5, vad_filter=True,
                                  condition_on_previous_text=False)
        segs = [(s.start, s.end, s.text.strip()) for s in segs]
        return segs, info.language, float(info.language_probability)
    return run


def _read(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8-sig") as f:   # -sig: tolerate Excel's BOM
        return list(csv.DictReader(f))


def _write(path: Path, rows: list[dict], fields: list[str], excel: bool = False):
    # Draft is written with a BOM so Excel shows accents correctly. The final manifest is plain UTF-8.
    with open(path, "w", newline="", encoding="utf-8-sig" if excel else "utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def _ts(s: float) -> str:
    return f"{int(s // 60)}:{s % 60:04.1f}"


def draft(manifest: Path, transcriber: Transcriber, model_name: str, out: Path | None = None,
          segments_out: Path | None = None, overwrite: bool = False, default_lang: str | None = None,
          log=print) -> Path:
    out = out or manifest.with_name(manifest.stem + "_draft.csv")
    segments_out = segments_out or manifest.with_name(manifest.stem + "_segments.csv")
    if out.exists() and not overwrite:
        raise SystemExit(f"{out} exists (it may hold your corrections). Use --overwrite to replace it.")
    base = manifest.parent
    rows, seg_rows = [], []
    for r in _read(manifest):
        path = r["noisy"] if Path(r["noisy"]).is_absolute() else str(base / r["noisy"])
        x8 = load_wav_8k(path)
        x16 = resample_poly(x8, 2, 1).astype(np.float32)
        lang = (r.get("lang") or "").strip().lower() or default_lang   # Whisper mis-detects Swahili often
        segs, det, prob = transcriber(x16, None if lang in (None, "mixed", "auto") else lang)
        text = " ".join(t for _, _, t in segs if t).strip()
        rows.append({**{k: r.get(k, "") for k in MANIFEST_FIELDS}, "transcript": text,
                     "lang": lang or det, "reviewed": "no", "duration_s": f"{len(x8) / 8000:.1f}",
                     "draft_model": model_name, "detected_lang": det, "lang_prob": f"{prob:.2f}"})
        seg_rows += [{"id": r["id"], "start": _ts(a), "end": _ts(b), "text": t} for a, b, t in segs]
        log(f"  {r['id']}: {len(x8) / 8000:.0f} s, {det} ({prob:.2f}), {len(text.split())} words")
    _write(out, rows, DRAFT_FIELDS, excel=True)
    _write(segments_out, seg_rows, ["id", "start", "end", "text"], excel=True)
    log(f"draft: {out}\nsegments: {segments_out}\n"
        "Correct each row while listening, set reviewed=yes, then run: finalize")
    return out


def finalize(manifest: Path, draft_path: Path | None = None, log=print) -> Path:
    draft_path = draft_path or manifest.with_name(manifest.stem + "_draft.csv")
    rows = _read(draft_path)
    pending = [r["id"] for r in rows if (r.get("reviewed") or "").strip().lower() not in ("yes", "y", "1")]
    if pending:
        raise SystemExit(f"not reviewed yet: {', '.join(pending)}. Correct them and set reviewed=yes.")
    empty = [r["id"] for r in rows if not (r.get("transcript") or "").strip()]
    if empty:
        raise SystemExit(f"empty transcript: {', '.join(empty)}")
    no_lang = [r["id"] for r in rows if not (r.get("lang") or "").strip()]
    if no_lang:
        raise SystemExit(f"missing lang (sw / en / mixed): {', '.join(no_lang)}")
    _write(manifest, [{k: (r.get(k) or "").strip() for k in MANIFEST_FIELDS} for r in rows], MANIFEST_FIELDS)
    log(f"manifest updated with {len(rows)} reviewed transcripts: {manifest}")
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("draft", help="transcribe clips into a review CSV")
    d.add_argument("--manifest", required=True, type=Path)
    d.add_argument("--model", default="medium",
                   help="faster-whisper size. Keep it different from the evaluation ASR (large-v3).")
    d.add_argument("--device", default="cpu")
    d.add_argument("--compute-type", default="int8")
    d.add_argument("--out", type=Path)
    d.add_argument("--overwrite", action="store_true")
    d.add_argument("--lang", help="force this language for clips whose manifest lang is empty (e.g. sw)")
    f = sub.add_parser("finalize", help="copy reviewed transcripts into the manifest")
    f.add_argument("--manifest", required=True, type=Path)
    f.add_argument("--draft", type=Path)
    a = ap.parse_args(argv)
    if a.cmd == "draft":
        if a.out is None and (a.manifest.with_name(a.manifest.stem + "_draft.csv")).exists() and not a.overwrite:
            raise SystemExit("draft CSV exists (it may hold your corrections). Use --overwrite to replace it.")
        print(f"loading faster-whisper {a.model} ({a.device}, {a.compute_type}) ...")
        draft(a.manifest, whisper_transcriber(a.model, a.device, a.compute_type), a.model, a.out,
              overwrite=a.overwrite, default_lang=a.lang)
    else:
        finalize(a.manifest, a.draft)


if __name__ == "__main__":
    main()
