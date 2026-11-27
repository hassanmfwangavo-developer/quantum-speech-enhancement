#!/usr/bin/env sh
set -eu
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1
exec .venv/bin/python -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --workers 1
