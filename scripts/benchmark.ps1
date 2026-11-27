$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path $PSScriptRoot -Parent)
& '.\.venv\Scripts\python.exe' cli.py benchmark --input samples/development_noisy.wav --model rnnoise --report reports/rnnoise_benchmark --repeats 2
exit $LASTEXITCODE
