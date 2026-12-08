"""Compare speech recognisers (ASR) on the same development clips, same settings.

Answers "which ASR should we use for Swahili phone calls?" with corpus WER/CER,
per language, with 95% bootstrap intervals and a paired comparison against the
first model listed. Every model hears exactly the same 8 kHz audio (upsampled
to 16 kHz for Whisper) and is scored with the same text normalisation.

Data: the same layouts as training.eval.evaluate (--data DIR or --manifest CSV),
e.g. the simulated phone-call dev set data/sim_v1/dev. QI data is refused: the
QI final test must never be used to choose a model.

Models (--models): keys from MODELS below, or
  ct2:<size | hf-repo | local dir>   faster-whisper / CTranslate2
  hf:<hf-repo | local dir>           Hugging Face transformers Whisper (pip install transformers)
Nothing is downloaded unless --allow-download is given (run once with Wi-Fi).

Examples:
  # see which candidates are on disk
  python -m training.eval.compare_asr --list
  # one-off download of the candidates (needs internet; transformers for hf: models)
  python -m training.eval.compare_asr --data data/sim_v1/dev --models whisper-large-v3 sunbird-51 --allow-download --limit 1 --out results/asr_compare_probe
  # the comparison (baseline = first model)
  python -m training.eval.compare_asr --data data/sim_v1/dev --language sw \
      --models whisper-large-v3 whisper-small sunbird-51 paza-turbo mollel-small --out results/asr_compare

Outputs in --out: summary.json and summary.md (aggregates only). Per-clip
hypotheses only with --save-hyps. A transcript cache (asr_cache.json) lets an
interrupted run resume; disable with --no-cache.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from . import metrics as M
from .evaluate import Item, load_wav_8k, items_from_dir, items_from_manifest

SR = 8000
WHISPER_SR = 16000
MAX_SECONDS = 30.0          # one Whisper window; longer clips are counted and flagged
LOCKED_DIRS = {"qi", "qi_test", "official_evaluation"}


@dataclass(frozen=True)
class ModelSpec:
    key: str
    backend: str            # "ct2" or "hf"
    source: str             # size name, HF repo id or local folder
    needs_language: bool = False   # must not auto-detect (e.g. Sunbird's remapped tokens)
    note: str = ""


MODELS = {m.key: m for m in [
    ModelSpec("whisper-small", "ct2", "small", note="OpenAI Whisper small (our dev-evaluation ASR)"),
    ModelSpec("whisper-medium", "ct2", "medium", note="OpenAI Whisper medium"),
    ModelSpec("whisper-large-v3", "ct2", "large-v3", note="OpenAI Whisper large-v3 (our QI-test ASR)"),
    ModelSpec("sunbird-51", "ct2", "Sunbird/faster-whisper-51-african-languages", needs_language=True,
              note="large-v3 fine-tuned on 51 African languages (Sunbird); pass language explicitly"),
    ModelSpec("paza-turbo", "hf", "microsoft/paza-whisper-large-v3-turbo",
              note="large-v3-turbo fine-tuned on Kenyan languages incl. Swahili (Microsoft)"),
    ModelSpec("mollel-small", "hf", "Mollel/ASR-Swahili-Small", note="Whisper small fine-tuned on Swahili"),
    ModelSpec("cdli-small", "hf", "cdli/whisper-small-swahili-afrivoice_cv",
              note="Whisper small, Swahili AfriVoice + Common Voice"),
    ModelSpec("mwangi-small", "hf", "ElizabethMwangi/whisper-small-swahili-afrivoice-cv",
              note="Whisper small, Swahili AfriVoice + Common Voice"),
    ModelSpec("adoamesh-small", "hf", "adoamesh/whisper-small-swh-finetuned",
              note="Whisper small fine-tuned on FLEURS-SLU Swahili"),
]}


def parse_model(spec: str) -> ModelSpec:
    if spec in MODELS:
        return MODELS[spec]
    backend, sep, source = spec.partition(":")
    if sep and backend in ("ct2", "hf") and source:
        return ModelSpec(spec, backend, source)
    raise SystemExit(f"Unknown model '{spec}'. Use one of {sorted(MODELS)} or ct2:<id> / hf:<id>.")


# --------------------------------------------------------------------------- data guard
def assert_development_data(paths) -> None:
    """Refuse QI / official evaluation data: it must never be used to choose a model."""
    for p in paths:
        if not p:
            continue
        parts = {s.lower() for s in Path(p).resolve().parts}
        hit = parts & LOCKED_DIRS
        if hit:
            raise SystemExit(f"Refusing '{p}': it is under '{sorted(hit)[0]}/'. QI and official "
                             "evaluation data must not be used to choose a model; use development data.")


# --------------------------------------------------------------------------- backends
def _snapshot_ready(repo: str) -> bool:
    """True if a HF repo has weights in the local cache (a README alone is not enough)."""
    try:
        from huggingface_hub import scan_cache_dir
        for r in scan_cache_dir().repos:
            if r.repo_id == repo:
                return any(f.file_name.endswith((".bin", ".safetensors"))
                           for rev in r.revisions for f in rev.files)
    except Exception:
        pass
    return False


def availability(spec: ModelSpec) -> str:
    if Path(spec.source).is_dir():
        return "local folder"
    if spec.backend == "ct2":
        try:
            from faster_whisper.utils import download_model
            # a README-only snapshot also "resolves"; require the weights
            folder = Path(download_model(spec.source, local_files_only=True))
            return "ready" if (folder / "model.bin").exists() else "not downloaded"
        except Exception:
            return "not downloaded"
    try:
        import transformers  # noqa: F401
    except ImportError:
        return "needs `pip install transformers`" + ("" if _snapshot_ready(spec.source) else "; not downloaded")
    return "ready" if _snapshot_ready(spec.source) else "not downloaded"


def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        try:
            import ctranslate2
            return "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
        except Exception:
            return "cpu"


class CT2Backend:
    def __init__(self, spec: ModelSpec, allow_download: bool, threads: int, beam_size: int, device: str = "cpu"):
        from faster_whisper import WhisperModel
        self.spec, self.beam_size = spec, beam_size
        self.model = WhisperModel(spec.source, device=device, compute_type="float16" if device == "cuda" else "int8",
                                  cpu_threads=threads, num_workers=1, local_files_only=not allow_download)

    def transcribe(self, x16: np.ndarray, language: str | None) -> str:
        # Same decoding as training/eval/asr.py and the API: beam 5, no VAD, no
        # conditioning on previous text, default temperature fallback.
        segs, _ = self.model.transcribe(x16, language=language, beam_size=self.beam_size,
                                        vad_filter=False, condition_on_previous_text=False)
        return " ".join(s.text.strip() for s in segs).strip()


class HFBackend:
    def __init__(self, spec: ModelSpec, allow_download: bool, threads: int, beam_size: int, device: str = "cpu"):
        try:
            import torch
            from transformers import WhisperForConditionalGeneration, WhisperProcessor
        except ImportError as exc:
            raise RuntimeError("hf: models need `pip install transformers`") from exc
        torch.set_num_threads(threads)
        self.torch, self.beam_size, self.device = torch, beam_size, device
        self.dtype = torch.float16 if device == "cuda" else torch.float32
        kw = {"local_files_only": not allow_download}
        self.processor = WhisperProcessor.from_pretrained(spec.source, **kw)
        self.model = WhisperForConditionalGeneration.from_pretrained(spec.source, torch_dtype=self.dtype, **kw)
        self.model = self.model.to(device).eval()

    def transcribe(self, x16: np.ndarray, language: str | None) -> str:
        feats = self.processor(x16, sampling_rate=WHISPER_SR, return_tensors="pt").input_features
        feats = feats.to(self.device, dtype=self.dtype)
        kw = {"task": "transcribe", "num_beams": self.beam_size, "max_new_tokens": 440}
        if language:
            kw["language"] = language
        with self.torch.inference_mode():
            ids = self.model.generate(feats, **kw)
        return self.processor.batch_decode(ids, skip_special_tokens=True)[0].strip()


def load_backend(spec: ModelSpec, allow_download: bool, threads: int, beam_size: int, device: str = "cpu"):
    cls = CT2Backend if spec.backend == "ct2" else HFBackend
    return cls(spec, allow_download, threads, beam_size, device)


# --------------------------------------------------------------------------- scoring
def corpus_rate(errs, refs) -> float | None:
    total = float(np.sum(refs))
    return float(np.sum(errs)) / total if total > 0 else None


def bootstrap(errs, refs, base_errs=None, base_refs=None, n: int = 1000, seed: int = 0):
    """95% interval of corpus WER (and of WER minus baseline WER, paired by clip)."""
    errs, refs = np.asarray(errs, float), np.asarray(refs, float)
    if len(errs) < 2 or refs.sum() == 0:
        return None, None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(errs), size=(n, len(errs)))
    den = np.maximum(refs[idx].sum(1), 1e-9)
    w = errs[idx].sum(1) / den
    ci = [float(np.percentile(w, 2.5)), float(np.percentile(w, 97.5))]
    if base_errs is None:
        return ci, None
    b_e, b_r = np.asarray(base_errs, float), np.asarray(base_refs, float)
    d = w - b_e[idx].sum(1) / np.maximum(b_r[idx].sum(1), 1e-9)
    return ci, [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def _cache_key(model: str, x8: np.ndarray, lang: str | None, beam: int) -> str:
    h = hashlib.sha1(np.ascontiguousarray(x8, dtype=np.float32).tobytes()).hexdigest()
    return f"cmp1|{model}|{lang or 'auto'}|{beam}|{h}"


def clip_language(item: Item, default: str, spec: ModelSpec) -> str | None:
    lang = item.lang or (None if default == "auto" else default)
    if lang is None and spec.needs_language:
        lang = "sw"     # e.g. Sunbird: auto-detection is unreliable by design
    return lang


def run(items: list[Item], specs: list[ModelSpec], backends: dict, *, audio: str = "noisy",
        language: str = "sw", beam_size: int = 5, cache: dict | None = None,
        load_seconds: dict | None = None, keep_hyps: bool = False, progress=print) -> dict:
    """Score every model on every clip. `backends` maps spec.key -> object with
    transcribe(x16, language) (or an exception string if it failed to load)."""
    conds = ["noisy", "clean"] if audio == "both" else [audio]
    clips = []
    for it in items:
        if not it.transcript:
            continue
        for cond in conds:
            path = it.noisy if cond == "noisy" else it.clean
            if path:
                clips.append((it, cond, path))
    if not clips:
        raise SystemExit("No clips with a transcript (and the requested audio). Nothing to score.")
    cache = {} if cache is None else cache
    per_clip = {s.key: [] for s in specs}
    hyps = []
    audio8 = {}
    for spec in specs:
        be = backends.get(spec.key)
        if not hasattr(be, "transcribe"):
            continue
        progress(f"[{spec.key}] {len(clips)} clips")
        for i, (it, cond, path) in enumerate(clips, 1):
            x8 = audio8.get(path)
            if x8 is None:
                x8 = audio8[path] = load_wav_8k(path)
            lang = clip_language(it, language, spec)
            k = _cache_key(spec.key, x8, lang, beam_size)
            t0 = time.perf_counter()
            if k in cache:
                hyp, secs = cache[k]["text"], cache[k]["seconds"]
            else:
                x16 = resample_poly(x8, WHISPER_SR // SR, 1).astype(np.float32)
                hyp = be.transcribe(x16, lang)
                secs = time.perf_counter() - t0
                cache[k] = {"text": hyp, "seconds": secs}
            we, wr = M.word_errors(it.transcript, hyp)
            ce, cr = M.char_errors(it.transcript, hyp)
            hw = len(M.normalize_text(hyp).split())
            per_clip[spec.key].append({"id": it.id, "cond": cond, "lang": it.lang or "unknown",
                                       "we": we, "wr": wr, "ce": ce, "cr": cr, "hyp_words": hw,
                                       "dur": len(x8) / SR, "secs": secs})
            if keep_hyps:
                hyps.append({"model": spec.key, "id": it.id, "audio": cond, "lang": it.lang or "",
                             "reference": it.transcript, "hypothesis": hyp})
            if i % 25 == 0:
                progress(f"  {i}/{len(clips)}")
    return {"summary": summarize(specs, per_clip, backends, load_seconds or {}), "hyps": hyps,
            "n_clips": len(clips), "long_clips": sum(len(audio8[p]) / SR > MAX_SECONDS for *_, p in clips)}


def _group_stats(rows, base_rows=None) -> dict:
    we = [r["we"] for r in rows]; wr = [r["wr"] for r in rows]
    ce = [r["ce"] for r in rows]; cr = [r["cr"] for r in rows]
    if base_rows is not None:
        base = {(r["id"], r["cond"]): r for r in base_rows}
        paired = [(r, base[(r["id"], r["cond"])]) for r in rows if (r["id"], r["cond"]) in base]
        _, dci = bootstrap([a["we"] for a, _ in paired], [a["wr"] for a, _ in paired],
                           [b["we"] for _, b in paired], [b["wr"] for _, b in paired])
        ci = bootstrap(we, wr)[0]
    else:
        ci, dci = bootstrap(we, wr)
    dur = sum(r["dur"] for r in rows)
    return {
        "clips": len(rows), "ref_words": int(sum(wr)),
        "wer": corpus_rate(we, wr), "wer_ci95": ci, "cer": corpus_rate(ce, cr),
        "wer_minus_baseline_ci95": dci,
        "empty_rate": float(np.mean([r["hyp_words"] == 0 for r in rows])) if rows else None,
        # hypothesis far longer than the reference: Whisper repetition / hallucination
        "runaway_rate": float(np.mean([r["hyp_words"] > 3 * max(r["wr"], 1) + 5 for r in rows])) if rows else None,
        "rtf": (sum(r["secs"] for r in rows) / dur) if dur else None,
    }


def summarize(specs, per_clip, backends, load_seconds) -> dict:
    base_key = specs[0].key
    out = {}
    for spec in specs:
        be = backends.get(spec.key)
        if not hasattr(be, "transcribe"):
            out[spec.key] = {"status": f"not run: {be}", "note": spec.note}
            continue
        rows, base_rows = per_clip[spec.key], per_clip.get(base_key) if spec.key != base_key else None
        groups = {"all": rows}
        for r in rows:
            groups.setdefault(f"{r['cond']}:{r['lang']}", []).append(r)
        stats = {}
        for name, g in groups.items():
            b = None
            if base_rows:
                keep = {(r["id"], r["cond"]) for r in g}
                b = [r for r in base_rows if (r["id"], r["cond"]) in keep]
            stats[name] = _group_stats(g, b)
        out[spec.key] = {"status": "ok", "backend": spec.backend, "source": spec.source,
                         "note": spec.note, "load_s": load_seconds.get(spec.key), "groups": stats}
    return out


# --------------------------------------------------------------------------- report
def _pct(v):
    return "–" if v is None else f"{100 * v:.1f}"


def _ci(v):
    return "–" if not v else f"{100 * v[0]:.1f} to {100 * v[1]:.1f}"


def to_markdown(result: dict, meta: dict) -> str:
    s = result["summary"]
    base = meta["models"][0]
    groups = sorted({g for m in s.values() if m.get("status") == "ok" for g in m["groups"]},
                    key=lambda g: (g != "all", g))
    lines = [f"# ASR comparison ({meta['created']})", "",
             f"Data: `{meta['data']}` · {result['n_clips']} scored clips · audio: {meta['audio']} · "
             f"default language: {meta['language']} · beam {meta['beam_size']}.",
             f"Baseline for paired differences: **{base}**. Corpus WER/CER after the same normalisation "
             "(lowercase, no punctuation). Lower is better. Intervals: 95% bootstrap over clips.", ""]
    if result["long_clips"]:
        lines += [f"Warning: {result['long_clips']} clip(s) are longer than {MAX_SECONDS:.0f} s; hf: models "
                  "only see the first 30 s, so their scores on those clips are pessimistic.", ""]
    for g in groups:
        lines += [f"## {g}", "", "| Model | Clips | WER % | WER 95% CI | WER − baseline (pp, 95% CI) | CER % | "
                  "Empty % | Runaway % | RTF |", "|---|---|---|---|---|---|---|---|---|"]
        ranked = sorted(((k, m["groups"][g]) for k, m in s.items() if m.get("status") == "ok" and g in m["groups"]),
                        key=lambda kv: kv[1]["wer"] if kv[1]["wer"] is not None else 9e9)
        for k, st in ranked:
            d = st["wer_minus_baseline_ci95"]
            rtf = "–" if st["rtf"] is None else f"{st['rtf']:.2f}"
            sig = "" if not d else (" ✓ better" if d[1] < 0 else (" ✗ worse" if d[0] > 0 else " ~ no clear difference"))
            lines.append(f"| {k} | {st['clips']} | {_pct(st['wer'])} | {_ci(st['wer_ci95'])} | "
                         f"{'baseline' if k == base else _ci(d) + sig} | {_pct(st['cer'])} | "
                         f"{_pct(st['empty_rate'])} | {_pct(st['runaway_rate'])} | {rtf} |")
        lines.append("")
    skipped = [(k, m) for k, m in s.items() if m.get("status") != "ok"]
    if skipped:
        lines += ["## Not run", ""] + [f"- **{k}**: {m['status']}" for k, m in skipped] + [""]
    lines += ["## Models", ""] + [f"- **{k}** ({m.get('backend', '?')}): {m.get('note', '')}"
                                  + (f" · load {m['load_s']:.1f} s" if m.get("load_s") else "")
                                  for k, m in s.items()] + [
        "", f"RTF = transcription seconds per second of audio on {meta.get('device', 'cpu')} (on CPU: int8 for "
        "ct2, float32 for hf, so not a like-for-like speed test). Runaway = hypothesis more than 3× the reference length "
        "(repetition/hallucination).",
        "Swahili-only fine-tunes are expected to fail on English clips; read the per-language tables."]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--data")
    src.add_argument("--manifest")
    ap.add_argument("--models", nargs="+", default=["whisper-large-v3", "whisper-small", "sunbird-51"],
                    help="first model is the baseline for paired differences")
    ap.add_argument("--list", action="store_true", help="show candidate models and whether they are on disk")
    ap.add_argument("--audio", choices=["noisy", "clean", "both"], default="noisy")
    ap.add_argument("--language", default="sw", help="language for clips without a lang column: sw, en or auto")
    ap.add_argument("--beam-size", type=int, default=5)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto",
                    help="cuda: float16 for every model; cpu: int8 (ct2) / float32 (hf)")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--allow-download", action="store_true", help="fetch missing models (needs internet)")
    ap.add_argument("--save-hyps", action="store_true", help="also write per-clip hypotheses (hyps.jsonl)")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--out", default="results/asr_compare")
    a = ap.parse_args(argv)
    for stream in (__import__("sys").stdout, __import__("sys").stderr):
        try:
            stream.reconfigure(errors="replace")   # Windows console (cp1252) vs ✓ − – in the report
        except (AttributeError, ValueError):
            pass

    specs = [parse_model(m) for m in a.models]
    if a.list:
        for spec in MODELS.values():
            print(f"{spec.key:18s} {spec.backend:4s} {availability(spec):45s} {spec.note}")
        return 0
    if not (a.data or a.manifest):
        ap.error("--data or --manifest is required (or use --list)")
    if len({s.key for s in specs}) != len(specs):
        ap.error("each model may be listed once")

    src_path = a.data or a.manifest
    assert_development_data([src_path])
    items = items_from_dir(Path(a.data)) if a.data else items_from_manifest(Path(a.manifest))
    assert_development_data([p for it in items for p in (it.noisy, it.clean)])
    if a.limit:
        items = items[: a.limit]
    print(f"{len(items)} clips, {sum(bool(i.transcript) for i in items)} with transcript")

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cache_path = out / "asr_cache.json"
    cache = {} if a.no_cache or not cache_path.exists() else json.loads(cache_path.read_text(encoding="utf-8"))

    device = resolve_device(a.device)
    print(f"device: {device}")
    backends, load_s = {}, {}
    for spec in specs:
        t0 = time.perf_counter()
        try:
            backends[spec.key] = load_backend(spec, a.allow_download, a.threads, a.beam_size, device)
            load_s[spec.key] = time.perf_counter() - t0
            print(f"loaded {spec.key} in {load_s[spec.key]:.1f} s")
        except Exception as exc:  # report and continue with the other models
            backends[spec.key] = f"{type(exc).__name__}: {str(exc).splitlines()[0][:200] if str(exc) else ''}"
            print(f"skipping {spec.key}: {backends[spec.key]}")
    if not any(hasattr(b, "transcribe") for b in backends.values()):
        raise SystemExit("No model could be loaded. Run with --list, then download (--allow-download).")
    if not hasattr(backends[specs[0].key], "transcribe"):
        print(f"warning: baseline {specs[0].key} did not load; paired differences will be empty")

    try:
        result = run(items, specs, backends, audio=a.audio, language=a.language, beam_size=a.beam_size,
                     cache=cache, load_seconds=load_s, keep_hyps=a.save_hyps)
    finally:
        if not a.no_cache:
            tmp = cache_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, cache_path)

    meta = {"created": dt.datetime.now().isoformat(timespec="seconds"), "data": src_path,
            "models": [s.key for s in specs], "audio": a.audio, "language": a.language,
            "beam_size": a.beam_size, "threads": a.threads, "limit": a.limit, "device": device,
            "normalisation": "training.eval.metrics.normalize_text"}
    (out / "summary.json").write_text(json.dumps({"meta": meta, "n_clips": result["n_clips"],
                                                  "long_clips": result["long_clips"],
                                                  "models": result["summary"]}, indent=2), encoding="utf-8")
    md = to_markdown(result, meta)
    (out / "summary.md").write_text(md, encoding="utf-8")
    if a.save_hyps:
        with open(out / "hyps.jsonl", "w", encoding="utf-8") as f:
            for h in result["hyps"]:
                f.write(json.dumps(h, ensure_ascii=False) + "\n")
    print(md)
    print(f"wrote {out}/summary.json and summary.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
