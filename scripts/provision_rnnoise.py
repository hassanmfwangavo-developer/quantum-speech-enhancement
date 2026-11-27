"""Provision the pinned native library only; never install the provider frontend."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audio_pipeline.native_assets import provision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--from-installed", action="store_true", help="Migrate the existing verified Windows provider without a download")
    source.add_argument("--wheel", help="Use an already downloaded, hash-pinned platform wheel")
    source.add_argument("--download", action="store_true", help="Explicitly download one pinned ~13.3MB platform wheel")
    args = parser.parse_args()
    print(json.dumps(provision(from_installed=args.from_installed, wheel=args.wheel), indent=2))
    from audio_pipeline.denoisers.rnnoise import RNNoiseDenoiser
    import numpy as np
    with_engine = RNNoiseDenoiser()
    try:
        frame = with_engine.process_frame(np.zeros(480, np.float32))
        if not np.isfinite(frame).all(): raise RuntimeError("Native inference verification failed")
    finally: with_engine.close()
    print("Local native inference verified. Model-weight redistribution rights remain unresolved.")


if __name__ == "__main__": main()
