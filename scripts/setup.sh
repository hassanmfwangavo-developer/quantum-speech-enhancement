#!/usr/bin/env sh
set -eu
cd "$(dirname "$0")/.."
if [ ! -e .venv/bin/python ]; then python3.11 -m venv .venv; fi
.venv/bin/python -c 'import sys; assert sys.version_info[:2]==(3,11), "Existing venv must be Python 3.11"'
.venv/bin/python -c 'import shutil; print("Free bytes:",shutil.disk_usage(".").free)'
dependencies=requirements-dev.txt
if [ -f requirements-verified.txt ]; then dependencies=requirements-verified.txt; fi
.venv/bin/python -m pip install --only-binary=:all: -r "$dependencies"
if [ ! -f models/rnnoise/runtime.json ]; then
  .venv/bin/python scripts/provision_rnnoise.py --download
fi
if .venv/bin/python -c 'import importlib.metadata; importlib.metadata.distribution("pyrnnoise")' 2>/dev/null; then
  .venv/bin/python -m pip uninstall -y pyrnnoise
fi
mkdir -p work/build-temp
TMPDIR="$PWD/work/build-temp" .venv/bin/python -m pip install --no-deps --no-build-isolation -e .
.venv/bin/python -c 'from audio_pipeline.denoisers.rnnoise import RNNoiseDenoiser; m=RNNoiseDenoiser();print(m.get_metadata());m.close()'
.venv/bin/python -m pip check
