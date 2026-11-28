"""Supplier waveform ONNX acceptance; no model is downloaded or trained."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[key] = "1"
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.model_acceptance import accept


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "license", "vectors", "output"):
        p.add_argument("--" + key, required=True)
    p.add_argument("--preflight", action="store_true")
    p.add_argument("--speech")
    p.add_argument("--speech-review")
    args = p.parse_args()
    try:
        result = accept(args.manifest, args.license, args.vectors, preflight=args.preflight,
                        speech_path=args.speech, speech_review=args.speech_review)
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
        print(result["status"])
        return 0 if args.preflight or result["accepted"] else 2
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        print("Model acceptance failed: " + type(exc).__name__, file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
