"""Run frozen paired evaluation locally on authorized infrastructure, without uploads."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[key] = "1"
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.private_workflow import evaluate, write_reports
from evaluation.wer import LocalWhisper
from audio_pipeline import AudioError, ModelUnavailable


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True)
    p.add_argument("--output", required=True, help="Private report prefix, producing JSON/CSV/Markdown")
    p.add_argument("--confirm-authorized", action="store_true", required=True)
    p.add_argument("--process-audio", action="store_true")
    p.add_argument("--measure-latency", action="store_true", help="One paced 10 ms run per noisy clip, each <=5 seconds")
    p.add_argument("--asr-model-dir", help="Existing local model only; never downloaded")
    p.add_argument("--language", choices=("sw", "en"))
    args = p.parse_args(argv)
    try:
        asr = LocalWhisper(args.asr_model_dir, args.language) if args.asr_model_dir else None
        result = evaluate(args.manifest, process_audio=args.process_audio or args.measure_latency,
                          asr=asr, measure_latency=args.measure_latency)
        write_reports(result, args.output)
        print("Aggregate JSON, CSV and Markdown written locally. Startup adoption remains independent.")
        return 0
    except (AudioError, ModelUnavailable, OSError, ValueError, TypeError, KeyError):
        # Private exceptions and paths are intentionally not echoed to shared terminals.
        print("Evaluation failed: check private manifest, model readiness and paired WAV validation.", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
