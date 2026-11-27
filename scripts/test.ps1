$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path $PSScriptRoot -Parent
Set-Location -LiteralPath $projectRoot
$env:OMP_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:RAYON_NUM_THREADS='1'
& '.\.venv\Scripts\python.exe' -m pytest --junitxml=reports/test-results.xml @args
exit $LASTEXITCODE
