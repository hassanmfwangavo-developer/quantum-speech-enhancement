"""Import consented development WAV recordings locally; no network operations."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.recordings import import_recordings
from audio_pipeline import AudioError


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True)
    p.add_argument("--destination", default=str(ROOT / "data/local_development/imported"))
    p.add_argument("--report", help="Optional private report path; defaults inside destination")
    p.add_argument("--confirm-authorized", action="store_true", required=True)
    args = p.parse_args(argv)
    destination = Path(args.destination).resolve()
    report_path = Path(args.report).resolve() if args.report else destination / "import-report.json"
    # In-repository private output must be ignored. External private storage is operator-owned.
    for path in (destination / "privacy-check.json", report_path):
        if path.is_relative_to(ROOT):
            check = subprocess.run(["git", "check-ignore", "-q", "--", path.relative_to(ROOT).as_posix()], cwd=ROOT)
            if check.returncode != 0:
                p.error("Private outputs within the repository must be covered by .gitignore")
    try:
        result = import_recordings(args.manifest, destination)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps({k: result[k] for k in ("accepted", "rejected", "privacy")}))
        return 2 if result["rejected"] else 0
    except (AudioError, OSError, ValueError):
        print("Import failed: invalid manifest or local storage. No recording was uploaded.", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
