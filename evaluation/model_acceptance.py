"""Supplier acceptance gate. Preflight is explicitly distinct from actual inference."""
import hashlib
import json
from pathlib import Path
import numpy as np
from audio_pipeline import AudioError, AudioPipeline, PipelineConfig
from audio_pipeline.denoisers.onnx_contract import load_manifest
from audio_pipeline.ingestion import read_wav
from .recordings import bounded_json
from .latency import measure_causal_latency
from .audio_metrics import audio_stats, reference_metrics


def declaration(path, artifact_sha):
    spec = bounded_json(path, 65536)
    required = ("model_sha256", "model_version", "weight_license", "code_license", "weight_source_url",
                "training_data_rights", "binary_redistribution_rights", "commercial_use_rights", "supplier_reviewed")
    if not isinstance(spec, dict) or any(k not in spec for k in required):
        raise AudioError("Incomplete model license declaration")
    if spec["model_sha256"] != artifact_sha or spec["supplier_reviewed"] is not True:
        raise AudioError("License declaration must bind to this artifact and be reviewed by its supplier")
    for key in ("weight_license", "code_license", "model_version", "weight_source_url", "training_data_rights"):
        if not isinstance(spec[key], str) or not 1 <= len(spec[key]) <= 4000 or spec[key].casefold() in ("unknown", "pending", "todo"):
            raise AudioError("License provenance/rights cannot remain unknown")
    if not spec["weight_source_url"].startswith("https://"):
        raise AudioError("An authoritative HTTPS weight provenance reference is required")
    if spec["commercial_use_rights"] is not True or spec["binary_redistribution_rights"] is not True:
        raise AudioError("Commercial and redistribution rights require explicit supplier declarations")
    return spec


def accept(manifest, license_path, vectors_path, *, preflight=False, speech_path=None, speech_review=None):
    spec, _ = load_manifest(manifest)
    license_spec = declaration(license_path, spec["model_sha256"])
    if license_spec["model_version"] != spec["version"]:
        raise AudioError("License and manifest versions disagree")
    vectors = bounded_json(vectors_path, 2_000_000)
    if not isinstance(vectors, dict) or vectors.get("model_sha256") != spec["model_sha256"]:
        raise AudioError("Test vectors must be bound to the model hash")
    frames = np.asarray(vectors.get("input_frames"), dtype=np.float32)
    expected = np.asarray(vectors.get("expected_output_frames"), dtype=np.float32)
    tolerance = vectors.get("absolute_tolerance", 1e-5)
    if (frames.ndim != 2 or not 2 <= frames.shape[0] <= 32 or frames.shape[1] != spec["frame_size"] or expected.shape != frames.shape
            or not np.isfinite(frames).all() or not np.isfinite(expected).all() or np.max(np.abs(frames)) > 1
            or type(tolerance) not in (float, int) or not 0 < tolerance <= .001):
        raise AudioError("Need 2..32 finite normalized frames with same-size expected outputs and tolerance <=0.001")
    result = {"model_sha256": spec["model_sha256"], "model_version": spec["version"], "manifest_integrity": "Verified",
              "license_declaration": "Supplier declaration validated; startup must review source evidence independently",
              "startup_license_approval": license_spec.get("startup_approved") is True,
              "runtime": "Pending", "latency": "Pending", "speech_preservation": "Pending", "accepted": False}
    if preflight:
        return {**result, "status": "Preflight only; actual model inference and acceptance pending"}
    import psutil
    from audio_pipeline.denoisers.onnx_engine import ONNXDenoiser
    process = psutil.Process(); original_affinity = process.cpu_affinity()
    process.cpu_affinity([min(original_affinity)])
    try:
        model = ONNXDenoiser(manifest)
        outputs = np.stack([model.process_frame(frame) for frame in frames])
        # Runtime verifies names/static shapes/float32/finite outputs and atomic recurrent state per frame.
        if not np.allclose(outputs, expected, atol=tolerance, rtol=0):
            raise AudioError("Supplier output vectors disagree with CPU inference")
        model.reset()
        repeated = np.stack([model.process_frame(frame) for frame in frames])
        if not np.allclose(outputs, repeated, atol=tolerance, rtol=0):
            raise AudioError("State reset is not reproducible")
        model.close()
        result["runtime"] = "Actual CPU inference, vectors and recurrent reset verified"
        if not speech_path or not speech_review:
            return {**result, "status": "Runtime checked; speech review and measured latency pending"}
        x = read_wav(speech_path).samples
        if len(x) > 40000:
            raise AudioError("Acceptance speech fixture must be <=5 seconds")
        review = bounded_json(speech_review, 65536)
        fixture_sha = hashlib.sha256(Path(speech_path).read_bytes()).hexdigest()
        if (not isinstance(review, dict) or review.get("model_sha256") != spec["model_sha256"]
                or review.get("fixture_sha256") != fixture_sha or review.get("speech_preserved") is not True
                or review.get("consented_or_licensed") is not True):
            raise AudioError("Human speech-preservation review must identify the model and licensed fixture hashes")
        cfg = PipelineConfig(model="onnx", model_path=str(Path(manifest).resolve()), fail_safe=False, max_chunk_samples=80)
        enhanced = AudioPipeline(cfg).process_array(x)
        if enhanced.metadata["fallback"] or len(enhanced.audio) != len(x):
            raise AudioError("Neural inference/output duration validation failed")
        controlled = [measure_causal_latency(x, cfg, chunk) for chunk in (2.5, 5, 10, 20)]
        paced = measure_causal_latency(x, cfg, 10, realtime=True)
        rss = process.memory_info().rss
        # 20 ms caller partitions are informative, but deployment contract limits live caller chunks to <=10 ms.
        valid = all(r["latency_target"] == "Achieved" for r in controlled[:3] + [paced])
        throughput = enhanced.metadata["throughput_x"]
        result.update({"causal_controlled": controlled, "causal_paced_10ms": paced, "sampled_rss_bytes": rss,
                       "audio": audio_stats(enhanced.audio), "clean_reference_metrics": reference_metrics(x, enhanced.audio),
                       "file_throughput_x": throughput, "cpu_affinity": process.cpu_affinity(),
                       "latency": "Achieved on finite <=10ms caller runs" if valid else "Not achieved or unverified",
                       "speech_preservation": "Human review supplied for this fixture only; representative multilingual/official evaluation still required",
                       "accepted": valid and throughput >= 5 and rss <= 512_000_000 and license_spec.get("startup_approved") is True,
                       "status": "Finite supplier acceptance only; startup license and official evaluation gates remain independent"})
        return result
    finally:
        process.cpu_affinity(original_affinity)
