"""Synthetic unit fixtures validate governance and scoring; never speech evidence."""
import hashlib
import json
from pathlib import Path
import wave

import numpy as np
import pytest
from audio_pipeline import AudioError
from audio_pipeline.ingestion import read_wav
from evaluation.recordings import import_recordings
from evaluation.private_workflow import evaluate, write_reports


def save(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def development_record():
    return {"id": "sw_s01", "audio": "source.wav", "reference": "maneno ya jaribio",
            "language": "sw", "consent": True, "transcript_verified": True}


def test_import_preserves_original_and_converts_stereo(tmp_path):
    source = tmp_path / "source.wav"
    x = np.repeat(np.arange(-1000, 1000, dtype="<i2")[:, None], 2, axis=1)
    with wave.open(str(source), "wb") as wav:
        wav.setparams((2, 2, 16000, 0, "NONE", "")); wav.writeframes(x.tobytes())
    before = hashlib.sha256(source.read_bytes()).hexdigest()
    manifest = save(tmp_path / "manifest.json", {"purpose": "development", "records": [development_record()]})
    report = import_recordings(manifest, tmp_path / "private")
    assert report["accepted"] == 1 and report["rejected"] == 0
    assert hashlib.sha256(source.read_bytes()).hexdigest() == before
    assert (tmp_path / "private/sw_s01/original.wav").read_bytes() == source.read_bytes()
    converted = read_wav(tmp_path / "private/sw_s01/telephone.wav")
    assert converted.sample_rate == 8000 and len(converted.samples) == 1000
    assert "maneno" not in json.dumps(report) and str(tmp_path) not in json.dumps(report)
    assert import_recordings(manifest, tmp_path / "private")["rejected"] == 1


@pytest.mark.parametrize("change", [{"consent": False}, {"transcript_verified": False}, {"reference": ""},
                                      {"split": "official_evaluation"}, {"audio": "../escape.wav"}, {"id": "../escape"}])
def test_import_rejects_unconsented_unverified_or_escaping(tmp_path, change):
    record = {**development_record(), **change}
    manifest = save(tmp_path / "manifest.json", {"purpose": "development", "records": [record]})
    report = import_recordings(manifest, tmp_path / "private")
    assert report["accepted"] == 0 and report["rejected"] == 1


def test_import_rejects_malformed_and_official_manifest(tmp_path):
    (tmp_path / "source.wav").write_bytes(b"not wav")
    manifest = save(tmp_path / "manifest.json", {"purpose": "development", "records": [development_record()]})
    report = import_recordings(manifest, tmp_path / "private")
    assert report["rejected"] == 1 and not (tmp_path / "private/sw_s01").exists()
    save(manifest, {"purpose": "official_evaluation", "records": [development_record()]})
    with pytest.raises(AudioError): import_recordings(manifest, tmp_path / "private")


def paired_manifest():
    return {"purpose": "official_evaluation", "engine_artifact_sha256": "a"*64, "frozen_config": {"model": "rnnoise", "wet": .8}, "records": [
        {"reference": "a b c d", "transcript_verified": True,
         "hypotheses": {"noisy": "a wrong c wrong", "enhanced_noisy": "a b c wrong", "clean": "a b c d", "enhanced_clean": "a b c d"},
         "key_details": {"amount": "100", "place": "town"}, "raw_details": {"place": "town"},
         "enhanced_details": {"amount": "100", "place": "town"}}]}


def test_paired_evaluation_aggregate_scores_and_privacy(tmp_path):
    result = evaluate(save(tmp_path / "manifest.json", paired_manifest()))
    assert result["noisy_wer"]["baseline_wer"] == .5
    assert result["noisy_wer"]["enhanced_wer"] == .25
    assert result["noisy_wer"]["relative_wer_reduction_percent"] == 50
    assert result["clean_wer_degradation_percentage_points"] == 0
    assert result["key_detail_improvement_percentage_points"] == 50
    assert result["performance"]["paced_stream_max_ms"] is None
    write_reports(result, tmp_path / "aggregate")
    for suffix in (".json", ".csv", ".md"):
        content = (tmp_path / ("aggregate" + suffix)).read_text(encoding="utf-8")
        assert "a b c d" not in content and str(tmp_path) not in content and "Pending" in content


def test_missing_hypotheses_and_partial_coverage_stay_pending(tmp_path):
    spec = paired_manifest(); spec["records"].append({"reference": "actual transcript", "transcript_verified": True})
    result = evaluate(save(tmp_path / "manifest.json", spec))
    for key in ("relative_wer_reduction_20_percent", "clean_wer_degradation_at_most_1_pp", "key_detail_improvement_15_pp"):
        assert result["targets"][key] == "Pending"
    spec["records"] = [spec["records"][1]]
    result = evaluate(save(tmp_path / "manifest.json", spec))
    assert result["noisy_wer"] is None and result["clean_wer"] is None


def test_empty_hypothesis_is_full_deletion_and_config_digest_changes(tmp_path):
    spec = paired_manifest(); spec["records"][0]["hypotheses"]["enhanced_noisy"] = ""
    manifest = save(tmp_path / "manifest.json", spec)
    result = evaluate(manifest)
    assert result["noisy_wer"]["enhanced_wer"] == 1
    spec["frozen_config"]["wet"] = .5; save(manifest, spec)
    assert evaluate(manifest)["frozen_config_sha256"] != result["frozen_config_sha256"]


def test_evaluation_rejects_excessive_text_and_escaping_audio(tmp_path):
    spec = paired_manifest(); spec["records"][0]["reference"] = "word " * 1001
    manifest = save(tmp_path / "manifest.json", spec)
    with pytest.raises(AudioError): evaluate(manifest)
    spec = paired_manifest(); spec["records"][0]["clean_audio"] = "../escape.wav"; save(manifest, spec)
    with pytest.raises(AudioError): evaluate(manifest)


@pytest.mark.neural
def test_native_rejects_nonfinite_without_corrupting_next_frame():
    from audio_pipeline.denoisers.rnnoise import RNNoiseDenoiser
    engine = RNNoiseDenoiser()
    try:
        for bad in (np.full(480, np.nan), np.full(480, np.inf), np.full(480, 1e30)):
            with pytest.raises(AudioError): engine.process_frame(bad)
        assert np.isfinite(engine.process_frame(np.zeros(480, np.float32))).all()
    finally: engine.close()


def test_supplier_license_requires_exact_hash_and_rights(tmp_path):
    from evaluation.model_acceptance import declaration
    spec = {"model_sha256": "a"*64, "model_version": "1", "weight_license": "MIT", "code_license": "MIT",
            "weight_source_url": "https://example.org/test-only", "training_data_rights": "synthetic unit fixture",
            "commercial_use_rights": True, "binary_redistribution_rights": True, "supplier_reviewed": True}
    path = save(tmp_path / "license.json", spec)
    assert declaration(path, "a"*64)["weight_license"] == "MIT"
    with pytest.raises(AudioError): declaration(path, "b"*64)
    spec["commercial_use_rights"] = False; save(path, spec)
    with pytest.raises(AudioError): declaration(path, "a"*64)


def test_supplier_preflight_does_not_claim_dummy_artifact_inference(tmp_path):
    from evaluation.model_acceptance import accept
    model = tmp_path / "model.onnx"; model.write_bytes(b"synthetic unit fixture; not an ONNX graph")
    digest = hashlib.sha256(model.read_bytes()).hexdigest()
    manifest = save(tmp_path / "model.json", {"name": "unit-fixture", "version": "test", "model_path": "model.onnx",
        "model_sha256": digest, "sample_rate": 8000, "frame_size": 4, "delay_samples": 0,
        "input_name": "audio", "output_name": "enhanced", "input_shape": [1, 4], "output_shape": [1, 4]})
    license_path = save(tmp_path / "license.json", {"model_sha256": digest, "model_version": "test", "weight_license": "MIT",
        "code_license": "MIT", "weight_source_url": "https://example.org/unit-only", "training_data_rights": "synthetic fixture",
        "commercial_use_rights": True, "binary_redistribution_rights": True, "supplier_reviewed": True})
    vectors = save(tmp_path / "vectors.json", {"model_sha256": digest, "input_frames": [[0]*4, [.1]*4], "expected_output_frames": [[0]*4, [0]*4]})
    report = accept(manifest, license_path, vectors, preflight=True)
    assert report["accepted"] is False and report["runtime"] == "Pending" and "Preflight only" in report["status"]
    assert report["startup_license_approval"] is False
