$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path $PSScriptRoot -Parent
Set-Location -LiteralPath $projectRoot
function Invoke-Checked([string]$program, [string[]]$arguments) {
    & $program @arguments
    if ($LASTEXITCODE -ne 0) { throw "Command failed: $program ($LASTEXITCODE)" }
}
$venvPython = Join-Path $projectRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $venvPython)) {
    $candidates = @(
        (Join-Path $env:LOCALAPPDATA 'Programs\Python\Python311\python.exe'),
        'C:\Program Files\Python311\python.exe'
    )
    $python311 = $null
    foreach ($candidate in $candidates) {
        if (Test-Path -LiteralPath $candidate) {
            $version = & $candidate -c 'import sys;print("%d.%d"%sys.version_info[:2])'
            if ($version -eq '3.11') { $python311 = $candidate; break }
        }
    }
    if (-not $python311) { throw 'Python 3.11 not found. Install it per user or create .venv with your known Python 3.11 path.' }
    Invoke-Checked $python311 @('-m','venv','.venv')
}
$version = & $venvPython -c 'import sys;print("%d.%d"%sys.version_info[:2])'
if ($version -ne '3.11') { throw 'Existing .venv is not Python 3.11. It has not been replaced.' }
Invoke-Checked $venvPython @('-c','import shutil;print("Free disk bytes:",shutil.disk_usage(".").free)')
$dependencyFile = if (Test-Path -LiteralPath 'requirements-verified.txt') { 'requirements-verified.txt' } else { 'requirements-dev.txt' }
Invoke-Checked $venvPython @('-m','pip','install','--only-binary=:all:','-r',$dependencyFile)
# Keep binary-provider packaging out of the runtime dependency environment.
if (Test-Path -LiteralPath 'models\rnnoise\runtime.json') {
    Write-Host 'Reusing the provisioned native asset; inference verification follows.'
} else {
    & $venvPython -c 'import importlib.metadata; importlib.metadata.distribution("pyrnnoise")' 2>$null
    if ($LASTEXITCODE -eq 0) {
        Invoke-Checked $venvPython @('scripts/provision_rnnoise.py','--from-installed')
    } else { Invoke-Checked $venvPython @('scripts/provision_rnnoise.py','--download') }
}
& $venvPython -c 'import importlib.metadata; importlib.metadata.distribution("pyrnnoise")' 2>$null
if ($LASTEXITCODE -eq 0) { Invoke-Checked $venvPython @('-m','pip','uninstall','-y','pyrnnoise') }
$buildTemp = Join-Path $projectRoot 'work\build-temp'
New-Item -ItemType Directory -Force -Path $buildTemp | Out-Null
$previousTemp = $env:TEMP; $previousTmp = $env:TMP
try {
    # Older setuptools interprets braces in the desktop sandbox temp path.
    # Override only this process's build temp; do not change system settings.
    $env:TEMP = $buildTemp; $env:TMP = $buildTemp
    Invoke-Checked $venvPython @('-m','pip','install','--no-deps','--no-build-isolation','-e','.')
} finally { $env:TEMP = $previousTemp; $env:TMP = $previousTmp }
Invoke-Checked $venvPython @('-c','import numpy,scipy,fastapi;from audio_pipeline.denoisers.rnnoise import RNNoiseDenoiser;m=RNNoiseDenoiser();print(m.get_metadata());m.close()')
Invoke-Checked $venvPython @('-m','pip','check')
Write-Host 'Setup complete. Optional DeepFilterNet: .venv\Scripts\python scripts\fetch_deepfilter.py'
Write-Host 'Optional ONNX and ASR dependencies/assets are not downloaded.'
