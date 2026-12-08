"""Measure WER through the integrated live pipeline (the running FastAPI service).

Offline evaluation (training/eval/evaluate.py) runs the model directly in Python. This
script instead sends every clip through the service the dashboard uses:

    original clip -> 8 kHz PCM16 WAV -> POST /api/audio/enhance (model, wet)
                  -> GET cleaned WAV  -> POST /api/audio/transcribe (before + after, one call)

so the numbers include ingestion, the streaming model runtime, fail-safe fallback, the
result store and the service's own Whisper settings. Every enhance response is checked:
if the service fell back to unprocessed audio, the clip is counted as a fallback and
the run is marked invalid, so a broken model can't pass as a "no change" result.

Start the service first (scripts/run.ps1, or uvicorn api.main:app), with the ASR model
you want to measure (QUANTUM_ASR_MODEL=small|medium|large-v3).

Data: development data only (--data DIR or --manifest CSV, same formats as
training/eval/evaluate.py), or --demo-samples for the public FSDD demo clip. QI and
official evaluation folders are refused. Only aggregate scores are written; transcripts
are never stored.

Examples:
  python scripts/measure_live_wer.py --demo-samples --language en
  python scripts/measure_live_wer.py --data data/sim_v1/dev --safety --limit 100
  python scripts/measure_live_wer.py --data data/sim_v1/dev --model rnnoise --out results/live_wer_rnnoise
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from evaluation.live_client import LiveService, to_api_wav
from training.eval import metrics as M
from training.eval.compare_asr import assert_development_data, bootstrap, corpus_rate
from training.eval.evaluate import TARGETS, Item, items_from_dir, items_from_manifest, load_wav_8k

MAX_SECONDS = 60          # api/main.py MAX_TRANSCRIBE_SECONDS
API_LANGUAGES = ("auto", "sw", "en")


def demo_items() -> list[Item]:
    """The public FSDD demo clip (digits 0, 1, 2 by one speaker, traffic noise at 5 dB)."""
    s = ROOT / "samples"
    return [Item("development", str(s / "development_noisy.wav"), str(s / "development_clean.wav"),
                 "zero one two", [["zero", "0"], ["one", "1"], ["two", "2"]], "en")]


def clip_language(item: Item, default: str) -> str:
    return item.lang if item.lang in API_LANGUAGES else default


EN_DIGITS = dict(zip("0123456789", "zero one two three four five six seven eight nine".split()))


def spell_digits(text: str) -> str:
    """English only: write single digits as words, so Whisper's "0, 1, 2" and the reference
    "zero one two" score the same. Multi-digit numbers and other languages are unchanged."""
    return " ".join(EN_DIGITS.get(w, w) for w in M.normalize_text(text).split())


def score(ref: str, hyp: str, keywords, lang: str | None = None) -> dict:
    if lang == "en":
        ref, hyp = spell_digits(ref), spell_digits(hyp)
    we, wn = M.word_errors(ref, hyp)
    ce, cn = M.char_errors(ref, hyp)
    return {"we": we, "wn": wn, "ce": ce, "cn": cn, "kw": M.keyword_hits(keywords, hyp) if keywords else 0,
            "empty": not hyp.strip()}


def measure(service: LiveService, items: list[Item], *, model: str, wet: float, language: str,
            safety: bool, log=print) -> list[dict]:
    """One row per (clip, input) with error counts only -- no text is kept."""
    rows = []
    for n, it in enumerate(items, 1):
        noisy = load_wav_8k(it.noisy)
        inputs = [("noisy", noisy)]
        if safety and it.clean:
            inputs.append(("clean", load_wav_8k(it.clean)))
        for name, x in inputs:
            row = {"id": it.id, "input": name, "lang": it.lang or "unknown", "seconds": len(x) / 8000,
                   "n_keywords": len(it.keywords)}
            if len(x) > MAX_SECONDS * 8000:
                rows.append({**row, "status": f"skipped: longer than {MAX_SECONDS} s"})
                continue
            try:
                before = to_api_wav(x)
                enh = service.enhance(before, model, wet)
                result, asr_s = service.transcribe(before, enh.audio, clip_language(it, language))
            except RuntimeError as exc:
                rows.append({**row, "status": f"error: {exc}"})
                log(f"[{n}/{len(items)}] {it.id} {name}: {exc}")
                continue
            md = enh.metadata
            rows.append({**row, "status": "fallback" if enh.fell_back else "ok",
                         "raw": score(it.transcript, result["before"]["text"], it.keywords, it.lang),
                         "enh": score(it.transcript, result["after"]["text"], it.keywords, it.lang),
                         "detected_language": result["after"].get("language"),
                         "enhance_request_s": enh.request_seconds, "transcribe_s": asr_s,
                         "model_throughput_x": md.get("throughput_x"),
                         "model_name": (md.get("model") or {}).get("name")})
        if n % 10 == 0 or n == len(items):
            log(f"[{n}/{len(items)}] clips done")
    return rows


def _rates(rows, key):
    get = lambda f: [r[key][f] for r in rows]
    return {"wer": corpus_rate(get("we"), get("wn")), "cer": corpus_rate(get("ce"), get("cn")),
            "empty_rate": float(np.mean(get("empty"))) if rows else None,
            "keyword_rate": (sum(get("kw")) / sum(r["n_keywords"] for r in rows))
            if sum(r["n_keywords"] for r in rows) else None}


def _median(v):
    v = [x for x in v if x is not None]
    return float(statistics.median(v)) if v else None


def group_summary(rows) -> dict:
    raw, enh = _rates(rows, "raw"), _rates(rows, "enh")
    _, wer_diff_ci = bootstrap([r["enh"]["we"] for r in rows], [r["enh"]["wn"] for r in rows],
                               [r["raw"]["we"] for r in rows], [r["raw"]["wn"] for r in rows])
    rel = (100 * (raw["wer"] - enh["wer"]) / raw["wer"]) if raw["wer"] else None
    kw_gain = (100 * (enh["keyword_rate"] - raw["keyword_rate"])) if raw["keyword_rate"] is not None else None
    return {"n_clips": len(rows), "audio_seconds": round(sum(r["seconds"] for r in rows), 1),
            "raw": raw, "enhanced": enh, "wer_rel_reduction_pct": rel,
            "wer_change_pp": 100 * (enh["wer"] - raw["wer"]) if raw["wer"] is not None else None,
            "wer_change_ci95_pp": [100 * v for v in wer_diff_ci] if wer_diff_ci else None,
            "keyword_gain_pp": kw_gain}


def summarize(rows: list[dict]) -> dict:
    scored = [r for r in rows if r["status"] in ("ok", "fallback")]
    out = {"counts": {s: sum(r["status"].startswith(s) for r in rows) for s in ("ok", "fallback", "skipped", "error")},
           "groups": {}, "timing": {}}
    noisy = [r for r in scored if r["input"] == "noisy"]
    clean = [r for r in scored if r["input"] == "clean"]
    if noisy:
        out["groups"]["noisy:all"] = group_summary(noisy)
        for lang in sorted({r["lang"] for r in noisy}):
            sub = [r for r in noisy if r["lang"] == lang]
            if len(sub) != len(noisy):
                out["groups"][f"noisy:{lang}"] = group_summary(sub)
    if clean:
        out["groups"]["clean:all"] = group_summary(clean)
    out["timing"] = {"enhance_request_s_median": _median([r["enhance_request_s"] for r in scored]),
                     "transcribe_both_s_median": _median([r["transcribe_s"] for r in scored]),
                     "model_throughput_x_median": _median([r["model_throughput_x"] for r in scored])}
    out["models_reported"] = sorted({r["model_name"] for r in scored if r.get("model_name")})
    out["checks"] = checks(out)
    return out


def checks(s: dict) -> dict:
    c = {"no_fallbacks": s["counts"]["fallback"] == 0 and s["counts"]["error"] == 0}
    g = s["groups"].get("noisy:all")
    if g and g["wer_rel_reduction_pct"] is not None:
        c["wer_rel_reduction_ge_target"] = g["wer_rel_reduction_pct"] >= TARGETS["wer_rel_reduction_pct"]
        ci = g["wer_change_ci95_pp"]
        c["wer_change_significant"] = None if ci is None else ("better" if ci[1] < 0 else "worse" if ci[0] > 0 else "unclear")
    if g and g["keyword_gain_pp"] is not None:
        c["keyword_gain_ge_target"] = g["keyword_gain_pp"] >= TARGETS["keyword_gain_pp"]
    cl = s["groups"].get("clean:all")
    if cl and cl["wer_change_pp"] is not None:
        c["clean_safety_within_target"] = cl["wer_change_pp"] <= TARGETS["safety_wer_delta_pp"]
    return c


def _p(v, d=1):
    return "–" if v is None else f"{100 * v:.{d}f}%"


def _n(v, d=2, suffix=""):
    return "–" if v is None else f"{v:.{d}f}{suffix}"


def to_markdown(s: dict, meta: dict) -> str:
    L = [f"# Live pipeline WER — {meta['model']} (wet {meta['wet']})", "",
         f"Run {meta['created']} against {meta['api']}. ASR on the service: {meta['asr_model']}. "
         f"Language setting: {meta['language']}. Data: {meta['data']}.", "",
         "Every clip went through the running service exactly like the dashboard: enhance → download → "
         "transcribe before & after. Corpus WER (total errors / total reference words).", "",
         f"Clips: {s['counts']['ok']} ok, {s['counts']['fallback']} fell back, {s['counts']['skipped']} skipped, "
         f"{s['counts']['error']} errors.", "",
         "| Group | Clips | Raw WER | Cleaned WER | Change (95% CI) | Rel. reduction | Raw CER | Cleaned CER | Key details raw → cleaned |",
         "|---|---|---|---|---|---|---|---|---|"]
    for name, g in s["groups"].items():
        ci = g["wer_change_ci95_pp"]
        change = _n(g["wer_change_pp"], 1, " pp") + (f" [{ci[0]:+.1f}, {ci[1]:+.1f}]" if ci else "")
        kw = f"{_p(g['raw']['keyword_rate'])} → {_p(g['enhanced']['keyword_rate'])}" if g["raw"]["keyword_rate"] is not None else "–"
        L.append(f"| {name} | {g['n_clips']} | {_p(g['raw']['wer'])} | {_p(g['enhanced']['wer'])} | {change} | "
                 f"{_n(g['wer_rel_reduction_pct'], 1, '%')} | {_p(g['raw']['cer'])} | {_p(g['enhanced']['cer'])} | {kw} |")
    t = s["timing"]
    L += ["", f"Timing (median per clip): enhance request {_n(t['enhance_request_s_median'], 2, ' s')}, "
              f"model {_n(t['model_throughput_x_median'], 1, '× real time')}, "
              f"transcribe both {_n(t['transcribe_both_s_median'], 1, ' s')}.", "", "## Checks", ""]
    L += [f"- {k}: {v}" for k, v in s["checks"].items()]
    L += ["", f"Targets: relative WER reduction ≥ {TARGETS['wer_rel_reduction_pct']:.0f}%, clean-speech WER change "
              f"≤ +{TARGETS['safety_wer_delta_pp']:.0f} pp, key-detail gain ≥ {TARGETS['keyword_gain_pp']:.0f} pp. "
              "With few clips the 95% interval is wide; treat it as a smoke check, not a result.", ""]
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--data", type=Path)
    src.add_argument("--manifest", type=Path)
    src.add_argument("--demo-samples", action="store_true", help="public FSDD demo clip in samples/")
    ap.add_argument("--api", default=os.getenv("QUANTUM_API", "http://127.0.0.1:8000"))
    ap.add_argument("--model", default="deepfilter_runb")
    ap.add_argument("--wet", type=float, default=1.0, help="dashboard default for deepfilter_runb is 1.0")
    ap.add_argument("--language", choices=API_LANGUAGES, default="auto",
                    help="used for clips without a lang column")
    ap.add_argument("--safety", action="store_true", help="also run clean references (clean-speech safety)")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "live_wer")
    a = ap.parse_args(argv)

    if a.demo_samples:
        items, data_label = demo_items(), "public FSDD demo clip (samples/)"
    else:
        assert_development_data([a.data, a.manifest])
        items = items_from_dir(a.data) if a.data else items_from_manifest(a.manifest)
        assert_development_data([p for it in items for p in (it.noisy, it.clean)])
        data_label = str(a.data or a.manifest)
    items = [it for it in items if it.transcript.strip()][: a.limit]
    if not items:
        raise SystemExit("No clips with reference transcripts.")

    service = LiveService(a.api)
    try:
        health = service.health()
        if not health.get("asr", {}).get("ready"):
            raise SystemExit(f"The service's ASR is not ready: {health.get('asr')}")
        service.require_model(a.model)
        print(f"{len(items)} clips -> {a.api} model={a.model} wet={a.wet} asr={health['asr']['model']}", flush=True)
        rows = measure(service, items, model=a.model, wet=a.wet, language=a.language, safety=a.safety)
    finally:
        service.close()

    summary = summarize(rows)
    meta = {"created": dt.datetime.now().isoformat(timespec="seconds"), "api": a.api, "model": a.model,
            "wet": a.wet, "language": a.language, "asr_model": health["asr"]["model"], "data": data_label,
            "service_version": health.get("version"), "contract_version": health.get("contract_version")}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "summary.json").write_text(json.dumps({"meta": meta, **summary}, indent=2), encoding="utf-8")
    md = to_markdown(summary, meta)
    (a.out / "summary.md").write_text(md, encoding="utf-8")
    sys.stdout.reconfigure(errors="replace")
    print(md)
    print(f"Wrote {a.out / 'summary.json'} and summary.md (aggregates only, no transcripts).")
    return 0 if summary["checks"].get("no_fallbacks") else 2


if __name__ == "__main__":
    raise SystemExit(main())
