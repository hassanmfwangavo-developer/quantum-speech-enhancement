#!/usr/bin/env sh
set -eu
cd "$(dirname "$0")/../.."
[ "$(uname -s)" = Linux ] || { echo 'Linux execution required'; exit 2; }
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1
python=.venv/bin/python
"$python" -c 'import sys; assert sys.version_info[:2]==(3,11), "Python 3.11 required"'
destination="work/linux-verification/$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$destination"
cp -R reports/final "$destination/delivered-final-reports"
# The benchmark uses reports/final. Restore each known benchmark output without deleting directories.
restore_reports() {
  for file in paired_benchmark.json paired_causal_events.csv; do
    if [ -f "reports/final/$file" ]; then cp "reports/final/$file" "$destination/$file"; fi
    if [ -f "$destination/delivered-final-reports/$file" ]; then cp "$destination/delivered-final-reports/$file" "reports/final/$file"; fi
  done
}
trap restore_reports EXIT HUP INT TERM
"$python" -m pip check > "$destination/pip-check.txt"
"$python" -m pytest -q --junitxml="$destination/tests.xml" > "$destination/tests.txt"
"$python" cli.py models > "$destination/models.json"
"$python" cli.py enhance --input samples/development_noisy.wav --output "$destination/rnnoise.wav" --model rnnoise > "$destination/rnnoise.json"
"$python" cli.py enhance --input samples/development_noisy.wav --output "$destination/deepfilter.wav" --model deepfilter > "$destination/deepfilter.json"
"$python" scripts/verify_http_handoff.py --output-dir "$destination/http" > "$destination/http-summary.json"
"$python" scripts/final_benchmark.py > "$destination/benchmark-summary.json"
echo "Execution completed; inspect target-specific throughput/latency and all evidence in $destination before acceptance."
