"""Offline, consent-gated development import. Never changes a source recording."""
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile

from audio_pipeline import PipelineConfig, AudioError
from audio_pipeline.ingestion import read_wav, write_wav
from audio_pipeline.resampling import resample


def bounded_json(path, limit=2_000_000):
    path = Path(path)
    if not path.is_file() or path.stat().st_size > limit:
        raise AudioError("Missing or oversized manifest")
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise AudioError("Invalid JSON manifest") from exc


def local_file(root, value):
    if not isinstance(value, str) or not value or Path(value).is_absolute():
        raise AudioError("Audio paths must be relative to the manifest directory")
    root = Path(root).resolve()
    path = (root / value).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise AudioError("Audio path escapes the manifest directory or is missing")
    return path


def transcript(value):
    if not isinstance(value, str) or not value.strip() or len(value) > 16000:
        raise AudioError("A real, nonempty reference transcript is required (maximum 16000 characters)")
    from .wer import normalize
    if not 1 <= len(normalize(value)) <= 1000:
        raise AudioError("Reference transcript requires 1..1000 words")
    return value


def import_recordings(manifest, destination):
    """Manifest schema in data/recording_kit. Per-record atomic new directories.

    Source files remain untouched, and a byte-identical original is retained.
    Caller must keep destination private; the CLI checks Git ignore rules.
    Reports contain counts and manifest row numbers, never transcripts/paths.
    """
    manifest = Path(manifest).resolve()
    spec = bounded_json(manifest)
    if not isinstance(spec, dict) or spec.get("purpose") != "development":
        raise AudioError("Import accepts development recordings only; official evaluation data is separate")
    records = spec.get("records")
    if not isinstance(records, list) or not 1 <= len(records) <= 200:
        raise AudioError("Import requires 1..200 development records")
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    report = {"purpose": "development", "accepted": 0, "rejected": 0, "records": [],
              "privacy": "Local only; transcripts and audio remain in private destination"}
    seen = set()
    for row, record in enumerate(records, 1):
        try:
            if not isinstance(record, dict) or record.get("consent") is not True:
                raise AudioError("Explicit recording and development-use consent required")
            if record.get("split", "development") != "development":
                raise AudioError("Official evaluation clips cannot enter the development importer")
            identifier = record.get("id", "")
            if not isinstance(identifier, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}", identifier):
                raise AudioError("Invalid recording identifier")
            if identifier in seen or (destination / identifier).exists():
                raise AudioError("Duplicate identifier or destination already exists; no overwrite allowed")
            seen.add(identifier)
            if record.get("transcript_verified") is not True:
                raise AudioError("Human verification of the actual spoken transcript is required")
            reference = transcript(record.get("reference"))
            if record.get("language") not in ("sw", "en", "sw-en"):
                raise AudioError("Language must be sw, en, or sw-en")
            source = local_file(manifest.parent, record.get("audio"))
            if "official_evaluation" in {p.casefold() for p in source.parts}:
                raise AudioError("Official evaluation folder is forbidden for development import")
            try:
                audio = read_wav(source, PipelineConfig(strict=False))
            except AudioError as exc:
                raise AudioError("Unsupported, malformed, empty, oversized or truncated WAV") from exc
            converted = resample(audio.samples, audio.sample_rate, 8000)
            # Rename only after all files are complete. A failed record leaves no partial record directory.
            with tempfile.TemporaryDirectory(prefix=".import-", dir=destination) as temporary:
                staging = Path(temporary) / identifier
                staging.mkdir()
                shutil.copyfile(source, staging / "original.wav")
                digest = hashlib.sha256((staging / "original.wav").read_bytes()).hexdigest()
                write_wav(staging / "telephone.wav", converted)
                phone = read_wav(staging / "telephone.wav")
                expected = (len(audio.samples) * 8000 + audio.sample_rate - 1) // audio.sample_rate
                if len(phone.samples) != expected:
                    raise AudioError("Converted audio duration verification failed")
                metadata = {"id": identifier, "audio": "telephone.wav", "original": "original.wav",
                            "source_sha256": digest, "telephone_sha256": hashlib.sha256((staging / "telephone.wav").read_bytes()).hexdigest(),
                            "reference": reference, "language": record["language"], "consent": True,
                            "transcript_verified": True, "split": "development", "source_metadata": audio.metadata,
                            "telephone_metadata": phone.metadata, "warnings": audio.warnings + phone.warnings}
                (staging / "manifest.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
                # Single-writer offline utility: destination existence checked above; rename never replaces a directory.
                staging.rename(destination / identifier)
            report["accepted"] += 1
            report["records"].append({"row": row, "status": "accepted", "samples_8000hz": len(phone.samples)})
        except (AudioError, OSError, ValueError) as exc:
            report["rejected"] += 1
            # OS exceptions may include a private path; never export their text.
            reason = str(exc) if isinstance(exc, AudioError) else "Local file operation failed"
            report["records"].append({"row": row, "status": "rejected", "reason": reason})
    return report
