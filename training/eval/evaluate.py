"""Evaluate enhancement systems on 8 kHz telephone clips; produces every Part F number.

Data (pick one):
  --data DIR       DIR/noisy/*.wav, optional DIR/clean/<same name>.wav, optional transcripts in
                   DIR/transcripts.csv (id,transcript,keywords,lang) or DIR/meta.csv (simulator)
  --manifest CSV   columns: id,noisy,clean,transcript,keywords,lang  (paths relative to the CSV;
                   clean/transcript/keywords/lang may be empty)

keywords: key details for the business measure, e.g.  "Juma | 5000/elfu tano | Kariakoo"
          ('|' between details, '/' between accepted spellings)

Examples:
  # synthetic dev set, signal metrics only (fast)
  python -m training.eval.evaluate --data data/sim_v1/dev --asr none \
      --systems raw rnnoise df3 df3:atten=15 df3:la0=1 --out results/dev_baselines

  # QI clips with WER, key details and the clean-clip safety check
  python -m training.eval.evaluate --manifest data/qi/dev.csv --asr small --safety \
      --systems raw df3 df3:atten=15 df:dir=models/ft_v1,name=ft_v1 --out results/qi_dev

  # Wilson, on private recordings: only aggregate scores are written
  python -m training.eval.evaluate --manifest private.csv --private --safety --out scores_only
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from . import metrics as M
from .systems import parse_spec

SR = 8000
# Part F targets (Tanzania IndabaX form)
TARGETS = {"wer_rel_reduction_pct": 20.0, "safety_wer_delta_pp": 1.0,
           "keyword_gain_pp": 15.0, "rtf_max": 0.2, "latency_ms_max": 30.0}


@dataclass
class Item:
    id: str
    noisy: str
    clean: str | None = None
    transcript: str = ""
    keywords: list = field(default_factory=list)
    lang: str | None = None


# --------------------------------------------------------------------------- data
def load_wav_8k(path: str) -> np.ndarray:
    x, sr = sf.read(path, dtype="float32", always_2d=False)
    if x.ndim == 2:
        x = x.mean(1)
    if sr != SR:
        from fractions import Fraction
        f = Fraction(SR, sr)
        x = resample_poly(x, f.numerator, f.denominator).astype(np.float32)
    return x


def _lang(v):
    v = (v or "").strip().lower()
    return None if v in ("", "auto", "mixed") else v


def items_from_dir(d: Path) -> list[Item]:
    text = {}
    for name in ("transcripts.csv", "meta.csv"):
        if (d / name).exists():
            with open(d / name, newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    text[r["id"]] = r
            break
    items = []
    for p in sorted((d / "noisy").glob("*.wav")):
        c = d / "clean" / p.name
        r = text.get(p.stem, {})
        items.append(Item(p.stem, str(p), str(c) if c.exists() else None,
                          r.get("transcript", "") or "", M.parse_keywords(r.get("keywords", "")),
                          _lang(r.get("lang"))))
    return items


def items_from_manifest(path: Path) -> list[Item]:
    base = path.parent
    res = lambda p: str(p if Path(p).is_absolute() else base / p) if p else None
    with open(path, newline="", encoding="utf-8-sig") as f:
        return [Item(r["id"], res(r["noisy"]), res(r.get("clean")), r.get("transcript", "") or "",
                     M.parse_keywords(r.get("keywords", "")), _lang(r.get("lang")))
                for r in csv.DictReader(f)]


# --------------------------------------------------------------------------- core
def evaluate(items: list[Item], systems: list, asr=None, safety: bool = False,
             language: str | None = None, save_audio: Path | None = None,
             signal_metrics: bool = True, log=print, checkpoint=None) -> list[dict]:
    """Returns one row per (item, system, input). input = 'noisy' or 'clean' (safety).
    checkpoint() is called every 10 clips (saves the ASR cache, so a run killed by a Colab
    disconnect resumes where it stopped instead of starting over)."""
    rows = []
    t_start = time.perf_counter()
    for n, it in enumerate(items, 1):
        noisy = load_wav_8k(it.noisy)
        clean = load_wav_8k(it.clean) if it.clean else None
        if clean is not None:
            L = min(len(noisy), len(clean))
            noisy, clean = noisy[:L], clean[:L]
        inputs = [("noisy", noisy)] + ([("clean", clean)] if safety and clean is not None else [])
        for sysm in systems:
            for inp_name, x in inputs:
                t0 = time.perf_counter()
                y = sysm(x)
                proc = time.perf_counter() - t0
                assert len(y) == len(x), f"{sysm.name} changed length {len(x)} -> {len(y)}"
                r = {"id": it.id, "system": sysm.name, "input": inp_name,
                     "dur_s": len(x) / SR, "proc_s": proc,
                     "lag_ms": 1000 * M.output_lag(x, y) / SR}
                if signal_metrics and clean is not None:
                    r.update(pesq_nb=M.pesq_nb(clean, y), stoi=M.stoi(clean, y), si_sdr=M.si_sdr(clean, y))
                if asr is not None and it.transcript:
                    hyp = asr.transcribe(y, it.lang or language)
                    r["hyp"] = hyp
                    r["word_err"], r["ref_words"] = M.word_errors(it.transcript, hyp)
                    r["hyp_words"] = len(M.normalize_text(hyp).split())
                    r["hallucination"] = int(r["hyp_words"] > 2 * r["ref_words"] + 3)
                    r["char_err"], r["ref_chars"] = M.char_errors(it.transcript, hyp)
                    if it.keywords:
                        r["kw_hit"], r["kw_total"] = M.keyword_hits(it.keywords, hyp), len(it.keywords)
                if save_audio is not None:
                    p = save_audio / sysm.name / inp_name / f"{it.id}.wav"
                    p.parent.mkdir(parents=True, exist_ok=True)
                    sf.write(p, np.clip(y, -1, 1), SR, subtype="PCM_16")
                rows.append(r)
        if n % 10 == 0 or n == len(items):
            el = time.perf_counter() - t_start
            eta = el / n * (len(items) - n)
            log(f"  {n}/{len(items)} clips  ({el / 60:.0f} min so far, ~{eta / 60:.0f} min left)")
            if checkpoint is not None:
                checkpoint()
    return rows


def _nanmean(v):
    v = [x for x in v if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return float(np.mean(v)) if v else None


def summarize(rows: list[dict], systems: list) -> dict:
    out = {}
    for s in systems:
        for inp in ("noisy", "clean"):
            rs = [r for r in rows if r["system"] == s.name and r["input"] == inp]
            if not rs:
                continue
            g = {"n_clips": len(rs), "audio_min": sum(r["dur_s"] for r in rs) / 60,
                 "rtf": sum(r["proc_s"] for r in rs) / sum(r["dur_s"] for r in rs),
                 "algorithmic_latency_ms": s.latency_ms}
            for k in ("pesq_nb", "stoi", "si_sdr"):
                g[k] = _nanmean([r.get(k) for r in rs])
            g["output_lag_ms"] = float(np.median([r["lag_ms"] for r in rs]))
            g["effective_latency_ms"] = s.latency_ms + max(0.0, g["output_lag_ms"])
            we, rw = sum(r.get("word_err", 0) for r in rs), sum(r.get("ref_words", 0) for r in rs)
            ce, rc = sum(r.get("char_err", 0) for r in rs), sum(r.get("ref_chars", 0) for r in rs)
            kh, kt = sum(r.get("kw_hit", 0) for r in rs), sum(r.get("kw_total", 0) for r in rs)
            g["wer_pct"] = 100 * we / rw if rw else None
            # per-clip errors capped at reference length: one hallucinating clip can't dominate
            wc = sum(min(r.get("word_err", 0), r.get("ref_words", 0)) for r in rs)
            g["wer_capped_pct"] = 100 * wc / rw if rw else None
            g["n_hallucination"] = sum(r.get("hallucination", 0) for r in rs)
            g["cer_pct"] = 100 * ce / rc if rc else None
            g["keyword_acc_pct"] = 100 * kh / kt if kt else None
            g["n_keywords"] = kt
            out.setdefault(s.name, {})[inp] = g
    return out


def compare_to_raw(summary: dict) -> dict:
    """Part F checks for each non-raw system against the raw baseline."""
    raw = summary.get("raw", {})
    res = {}
    for name, g in summary.items():
        if name == "raw":
            continue
        n, c = g.get("noisy", {}), g.get("clean")
        rn, rc = raw.get("noisy", {}), raw.get("clean")
        chk = {}
        # capped WER: relative reduction from un-capped WER rewards "fewer hallucination loops"
        if n.get("wer_capped_pct") is not None and rn.get("wer_capped_pct"):
            red = 100 * (rn["wer_capped_pct"] - n["wer_capped_pct"]) / rn["wer_capped_pct"]
            chk["wer_rel_reduction_pct"] = {"value": red, "target": f">= {TARGETS['wer_rel_reduction_pct']}",
                                            "pass": red >= TARGETS["wer_rel_reduction_pct"]}
        if c and rc and c.get("wer_capped_pct") is not None and rc.get("wer_capped_pct") is not None:
            d = c["wer_capped_pct"] - rc["wer_capped_pct"]
            chk["safety_wer_delta_pp"] = {"value": d, "target": f"<= {TARGETS['safety_wer_delta_pp']}",
                                          "pass": d <= TARGETS["safety_wer_delta_pp"]}
        if n.get("keyword_acc_pct") is not None and rn.get("keyword_acc_pct") is not None:
            d = n["keyword_acc_pct"] - rn["keyword_acc_pct"]
            chk["keyword_gain_pp"] = {"value": d, "target": f">= {TARGETS['keyword_gain_pp']}",
                                      "pass": d >= TARGETS["keyword_gain_pp"]}
        chk["rtf"] = {"value": n["rtf"], "target": f"<= {TARGETS['rtf_max']} (5x real time)",
                      "pass": n["rtf"] <= TARGETS["rtf_max"]}
        lat = n["effective_latency_ms"]  # algorithmic + any delay the model adds to the speech
        chk["effective_latency_ms"] = {"value": lat, "target": f"<= {TARGETS['latency_ms_max']}",
                                       "pass": lat <= TARGETS["latency_ms_max"]}
        res[name] = chk
    return res


def _f(v, d=2):
    return "n/a" if v is None else f"{v:.{d}f}"


def to_markdown(summary: dict, checks: dict, meta: dict) -> str:
    L = [f"# Evaluation: {meta['data']}", "",
         f"{meta['timestamp']} · {meta['n_items']} clips · ASR: {meta['asr']} · threads: {meta['threads']}", ""]
    for inp, title in (("noisy", "Noisy input"), ("clean", "Safety: clean input")):
        rows = [(n, g[inp]) for n, g in summary.items() if inp in g]
        if not rows:
            continue
        L += [f"## {title}", "",
              "| system | WER % (capped) | WER % | hallucinated clips | CER % | key details % | PESQ-NB | STOI | "
              "SI-SDR dB | RTF | algo latency ms | output lag ms | effective latency ms |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for n, g in rows:
            L.append(f"| {n} | {_f(g['wer_capped_pct'], 1)} | {_f(g['wer_pct'], 1)} | {g['n_hallucination']} | "
                     f"{_f(g['cer_pct'], 1)} | {_f(g['keyword_acc_pct'], 1)} | "
                     f"{_f(g['pesq_nb'])} | {_f(g['stoi'], 3)} | {_f(g['si_sdr'], 1)} | {_f(g['rtf'], 3)} | "
                     f"{_f(g['algorithmic_latency_ms'], 0)} | {_f(g['output_lag_ms'], 1)} | "
                     f"{_f(g['effective_latency_ms'], 0)} |")
        L.append("")
    if checks:
        L += ["## Part F targets vs raw", "", "| system | check | value | target | result |", "|---|---|---|---|---|"]
        for n, chk in checks.items():
            for k, c in chk.items():
                L.append(f"| {n} | {k} | {_f(c['value'])} | {c['target']} | {'PASS' if c['pass'] else 'FAIL'} |")
        L.append("")
    return "\n".join(L)


# --------------------------------------------------------------------------- CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--data")
    src.add_argument("--manifest")
    ap.add_argument("--systems", nargs="+", default=["raw", "rnnoise", "df3"])
    ap.add_argument("--asr", default="small", help="faster-whisper size (tiny/base/small/medium/large-v3) or 'none'")
    ap.add_argument("--asr-device", default="cpu")
    ap.add_argument("--asr-compute-type", default="int8")
    ap.add_argument("--language", default=None, help="default ASR language if a clip has none (sw/en)")
    ap.add_argument("--safety", action="store_true", help="also run systems on clean clips (word-safety check)")
    ap.add_argument("--no-signal-metrics", action="store_true")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--threads", type=int, default=1, help="torch threads for enhancement (RTF fairness)")
    ap.add_argument("--save-audio", action="store_true", help="write enhanced wavs (for listening / demo)")
    ap.add_argument("--private", action="store_true",
                    help="write only aggregate scores: no clip ids, transcripts, hypotheses or audio")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    import torch
    torch.set_num_threads(a.threads)

    items = items_from_dir(Path(a.data)) if a.data else items_from_manifest(Path(a.manifest))
    items = items[: a.limit] if a.limit else items
    if not items:
        raise SystemExit("no clips found")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    n_tr = sum(bool(i.transcript) for i in items)
    n_cl = sum(bool(i.clean) for i in items)
    print(f"{len(items)} clips ({n_cl} with clean reference, {n_tr} with transcript)")

    systems = [parse_spec(s) for s in a.systems]
    if "raw" not in [s.name for s in systems]:
        systems.insert(0, parse_spec("raw"))
    print("systems:", ", ".join(s.name for s in systems))

    asr = None
    if a.asr != "none" and n_tr:
        from .asr import WhisperASR
        cache = None if a.private else Path(a.out).parent / ".asr_cache.json"
        asr = WhisperASR(a.asr, a.asr_device, a.asr_compute_type, cache_path=cache)

    rows = evaluate(items, systems, asr, a.safety, a.language,
                    None if (a.private or not a.save_audio) else out / "audio",
                    not a.no_signal_metrics, log=lambda m: print(m, flush=True),
                    checkpoint=asr.save if asr else None)
    if asr:
        asr.save()

    summary = summarize(rows, systems)
    checks = compare_to_raw(summary)
    meta = {"timestamp": dt.datetime.now().isoformat(timespec="seconds"),
            "data": "private" if a.private else (a.data or a.manifest),
            "n_items": len(items), "asr": a.asr, "threads": a.threads,
            "systems": [s.describe() for s in systems], "targets": TARGETS}
    (out / "summary.json").write_text(json.dumps({"meta": meta, "summary": summary, "checks": checks},
                                                 indent=2, ensure_ascii=False), encoding="utf-8")
    md = to_markdown(summary, checks, meta)
    (out / "summary.md").write_text(md, encoding="utf-8")
    if not a.private:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(out / "per_clip.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    # run log: makes repeated runs on the locked test set visible to the team
    log = out.parent / "run_log.csv"
    new = not log.exists()
    with open(log, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["timestamp", "data", "n_items", "systems", "out"])
        w.writerow([meta["timestamp"], meta["data"], len(items), " ".join(a.systems), str(out)])
    print("\n" + md)
    print(f"written: {out}/summary.md, summary.json" + ("" if a.private else ", per_clip.csv"))


if __name__ == "__main__":
    main()
