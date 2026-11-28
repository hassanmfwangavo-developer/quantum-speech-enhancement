"""Frozen, aggregate-only paired evaluation on the owner's authorized machine."""
from dataclasses import asdict
import csv
import hashlib
import json
from pathlib import Path
import re
import tempfile
from time import perf_counter

import numpy as np
from audio_pipeline import AudioPipeline, PipelineConfig, AudioError
from audio_pipeline.ingestion import read_wav, write_wav
from .recordings import bounded_json, local_file, transcript
from .wer import paired_wer, word_errors, normalize
from .key_details import detail_accuracy
from .latency import measure_causal_latency


def hypothesis(value):
    if not isinstance(value, str) or len(value) > 16000 or len(normalize(value)) > 1000:
        raise AudioError("Hypothesis must be a bounded string (empty recognition is permitted)")
    return value


def evaluate(manifest, *, process_audio=False, asr=None, measure_latency=False):
    """No scores are inferred from absent hypotheses. Supplied hypotheses are scored as supplied.

    ASR callable is optional and invoked identically on clean/noisy and enhanced counterparts.
    Temporary enhancement WAV files are deleted on exit. No transcript or clip ID leaves this function.
    """
    path = Path(manifest).resolve()
    spec = bounded_json(path)
    if not isinstance(spec, dict) or spec.get("purpose") not in ("official_evaluation", "development"):
        raise AudioError("Declare evaluation purpose explicitly")
    records = spec.get("records")
    if not isinstance(records, list) or not 1 <= len(records) <= 200:
        raise AudioError("Evaluation requires 1..200 records")
    settings = spec.get("frozen_config")
    if not isinstance(settings, dict) or not settings.get("model"):
        raise AudioError("A frozen model configuration is required")
    cfg = PipelineConfig(**{**settings, "fail_safe": False, "strict": True})
    if cfg.model not in ("rnnoise", "rnnoise_legacy", "deepfilter", "onnx"):
        raise AudioError("Frozen evaluation requires an explicit neural engine")
    artifact_sha = spec.get("engine_artifact_sha256")
    if not isinstance(artifact_sha, str) or not re.fullmatch("[0-9a-f]{64}", artifact_sha) or artifact_sha == "0" * 64:
        raise AudioError("Freeze the exact engine artifact SHA256 as well as its configuration")
    if process_audio or asr is not None:
        if cfg.model in ("rnnoise","rnnoise_legacy"):
            from audio_pipeline.denoisers.rnnoise import RNNoiseDenoiser
            from audio_pipeline.denoisers.rnnoise_legacy import LegacyRNNoiseDenoiser
            engine = (RNNoiseDenoiser if cfg.model=='rnnoise' else LegacyRNNoiseDenoiser)(cfg.model_path)
            try: actual_sha = hashlib.sha256(engine.path.read_bytes()).hexdigest()
            finally: engine.close()
        elif cfg.model == "deepfilter":
            from audio_pipeline.denoisers.deepfilter import DeepFilterFile
            engine = DeepFilterFile(cfg.model_path)
            actual_sha = hashlib.sha256(engine.path.read_bytes()).hexdigest()
        else:
            from audio_pipeline.denoisers.onnx_contract import load_manifest
            model_spec, _ = load_manifest(cfg.model_path)
            actual_sha = model_spec["model_sha256"]
        if actual_sha != artifact_sha:
            raise AudioError("Installed engine differs from the frozen evaluation artifact")
    frozen = asdict(cfg)
    # Do not export private model paths; retain a reproducibility digest of the complete local config.
    config_sha = hashlib.sha256(json.dumps(frozen, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    public_config = {k: v for k, v in frozen.items() if k != "model_path"}
    pairs, clean_pairs = [], []
    detail_before = detail_after = detail_total = detail_clips = 0
    durations = []; service = []; causal = []; audio_pairs = 0
    for record in records:
        if not isinstance(record, dict):
            raise AudioError("Each evaluation record must be an object")
        reference = transcript(record.get("reference"))
        if record.get("transcript_verified") is not True:
            raise AudioError("Actual reference transcripts must be human verified")
        hyps = dict(record.get("hypotheses", {}))
        for key, value in hyps.items():
            if key not in ("noisy", "enhanced_noisy", "clean", "enhanced_clean"):
                raise AudioError("Unknown hypothesis condition")
            hypothesis(value)
        paths = {}
        for condition in ("clean", "noisy"):
            if record.get(condition + "_audio"):
                paths[condition] = local_file(path.parent, record[condition + "_audio"])
        if paths and len(paths) != 2:
            raise AudioError("Provide both clean and noisy paired WAV paths")
        if paths:
            audios = {key: read_wav(value, cfg).samples for key, value in paths.items()}
            if len(audios["clean"]) != len(audios["noisy"]):
                raise AudioError("Clean/noisy pair must have identical sample counts and alignment")
            audio_pairs += 1
            if process_audio or asr is not None:
                with tempfile.TemporaryDirectory(prefix="quantum-private-eval-") as temporary:
                    for condition, x in audios.items():
                        start = perf_counter()
                        result = AudioPipeline(cfg).process_array(x)
                        elapsed = perf_counter() - start
                        if result.metadata.get("fallback") or len(result.audio) != len(x) or not np.isfinite(result.audio).all():
                            raise AudioError("Enhancement failed the neural/duration/finite acceptance check")
                        if condition == "noisy":
                            durations.append(len(x) / 8000); service.append(elapsed)
                            if measure_latency:
                                if len(x) > 40000:
                                    raise AudioError("Latency measurement requires a separately selected paired clip <=5 seconds")
                                causal.append(measure_causal_latency(x, cfg, 10, realtime=True))
                        if asr is not None:
                            dest = Path(temporary) / (condition + ".wav")
                            write_wav(dest, result.audio)
                            hyps[condition] = hypothesis(asr.transcribe(paths[condition]))
                            hyps["enhanced_" + condition] = hypothesis(asr.transcribe(dest))
        elif process_audio or asr is not None or measure_latency:
            raise AudioError("Processing/ASR/latency requires actual clean and noisy audio paths")
        if all(k in hyps for k in ("noisy", "enhanced_noisy")):
            pairs.append({"reference": reference, "raw_hypothesis": hyps["noisy"], "enhanced_hypothesis": hyps["enhanced_noisy"]})
        if all(k in hyps for k in ("clean", "enhanced_clean")):
            clean_pairs.append({"reference": reference, "raw_hypothesis": hyps["clean"], "enhanced_hypothesis": hyps["enhanced_clean"]})
        labels = record.get("key_details")
        if labels:
            if not isinstance(labels, dict) or len(labels) > 100:
                raise AudioError("Key details must be a bounded annotated dictionary")
            for value in labels.values(): transcript(str(value))
            if "raw_details" in record and "enhanced_details" in record:
                for field in ("raw_details", "enhanced_details"):
                    if not isinstance(record[field], dict) or len(record[field]) > 100:
                        raise AudioError("Detail predictions must be bounded dictionaries")
                    for value in record[field].values(): hypothesis(str(value))
                before = detail_accuracy(labels, record["raw_details"])
                after = detail_accuracy(labels, record["enhanced_details"])
                detail_before += before["correct"]; detail_after += after["correct"]; detail_total += before["total"]
                detail_clips += 1
    noisy = paired_wer(pairs) if pairs else None
    clean = paired_wer(clean_pairs) if clean_pairs else None
    clean_pp = 100 * (clean["enhanced_wer"] - clean["baseline_wer"]) if clean else None
    detail_pp = 100 * (detail_after - detail_before) / detail_total if detail_total else None
    live = [r["latency_from_sample_capture"]["max_ms"] for r in causal]
    verified_latency = bool(causal) and all(r["alignment"]["verified"] and not r["session"]["fallback"] for r in causal)
    # A finite aggregate throughput does not establish single-core affinity. Report it without granting that target.
    throughput = sum(durations) / sum(service) if service else None
    complete_noisy = len(pairs) == len(records)
    complete_clean = len(clean_pairs) == len(records)
    def status(value, passes, complete=True):
        return "Pending" if value is None or not complete else "Achieved on supplied evaluation" if passes else "Not achieved on supplied evaluation"
    return {"purpose": spec["purpose"], "clips": len(records), "audio_pairs_validated": audio_pairs,
            "frozen_config_sha256": config_sha, "engine_artifact_sha256": artifact_sha, "frozen_config": public_config,
            "noisy_wer": noisy, "clean_wer": clean, "clean_wer_degradation_percentage_points": clean_pp,
            "key_detail_improvement_percentage_points": detail_pp,
            "coverage": {"noisy_hypothesis_pairs": len(pairs), "clean_hypothesis_pairs": len(clean_pairs), "annotated_detail_clips": detail_clips, "annotated_details_scored": detail_total},
            "performance": {"audio_seconds": sum(durations) if durations else None, "file_service_seconds": sum(service) if service else None,
                            "file_throughput_x": throughput, "file_rtf": 1 / throughput if throughput else None,
                            "paced_stream_max_ms": max(live) if live else None, "latency_alignment_verified": verified_latency,
                            "single_core_affinity": "Not established by this evaluator; use final benchmark tool on target host"},
            "targets": {"relative_wer_reduction_20_percent": status(noisy["relative_wer_reduction_percent"] if noisy else None, bool(noisy and noisy["relative_wer_reduction_percent"] is not None and noisy["relative_wer_reduction_percent"] >= 20), complete_noisy),
                        "clean_wer_degradation_at_most_1_pp": status(clean_pp, clean_pp is not None and clean_pp <= 1, complete_clean),
                        "key_detail_improvement_15_pp": status(detail_pp, detail_pp is not None and detail_pp >= 15, detail_clips == len(records)),
                        "stream_latency_strictly_below_30_ms": status(max(live) if live else None, bool(live and max(live) < 30), verified_latency),
                        "one_core_throughput_at_least_5x": "Pending target-host affinity benchmark",
                        "startup_adoption": "Pending Wilson's independent decision"},
            "asr": "local offline proxy; not production ASR" if asr is not None else "owner-supplied hypotheses; provenance must be independently verified",
            "privacy": "Aggregate only; no transcript, audio, clip ID, or private path exported",
            "method": "Corpus word errors / corpus reference words; paired conditions and frozen configuration. Missing pairs remain pending. Official data is evaluation only; no tuning."}


def write_reports(result, prefix):
    prefix = Path(prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    prefix.with_suffix(".json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    rows = []
    def flatten(value, key=""):
        if isinstance(value, dict):
            for child, item in value.items(): flatten(item, key + "." + child if key else child)
        else: rows.append({"metric": key, "value": "Pending" if value is None else value})
    flatten(result)
    with prefix.with_suffix(".csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=("metric", "value")); writer.writeheader(); writer.writerows(rows)
    lines = ["# Private paired evaluation — aggregate report", "", "No transcripts or private audio are exported.", "", "| Metric | Value |", "|---|---|"]
    for row in rows:
        lines.append("| " + row["metric"] + " | " + str(row["value"]).replace("|", "\\|").replace("\n", " ") + " |")
    prefix.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
