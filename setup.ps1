[CmdletBinding()]
param([switch]$RFOnly, [switch]$NoLaunch)
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    Write-Host '[1/5] Checking Python 3.10-3.12' -ForegroundColor Cyan
    $pythonCommand = Get-Command python -ErrorAction Stop
    & $pythonCommand.Source -c "import sys; assert (3,10) <= sys.version_info[:2] <= (3,12), 'Use Python 3.10, 3.11 or 3.12'"
    if ($LASTEXITCODE -ne 0) { throw 'A supported Python version is required.' }
    Write-Host '[2/5] Creating isolated environment' -ForegroundColor Cyan
    if (-not (Test-Path -LiteralPath '.venv/Scripts/python.exe')) {
        & $pythonCommand.Source -m venv .venv
        if ($LASTEXITCODE -ne 0) { throw 'Environment creation failed.' }
    }
    $venvPython = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
    Write-Host '[3/5] Installing application dependencies' -ForegroundColor Cyan
    & $venvPython -m pip install -r requirements-core.txt
    if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
    if (-not $RFOnly) {
        & $venvPython -m pip install 'tensorflow>=2.13,<3'
        if ($LASTEXITCODE -ne 0) { throw 'TensorFlow installation failed. Use -RFOnly for explicitly reduced mode.' }
    }
    Write-Host '[4/5] Checking application and model readiness' -ForegroundColor Cyan
    & $venvPython app.py doctor
    if ($LASTEXITCODE -ne 0) { throw 'Application checks failed.' }
    Write-Host '[5/5] Ready: DNS Tunnel Observatory' -ForegroundColor Green
    if (-not ((Test-Path -LiteralPath 'models/random_forest.pkl') -and
              (Test-Path -LiteralPath 'models/scaler.pkl'))) {
        Write-Host 'Use the dashboard Setup page to train the detection models.'
    }
    if (-not $NoLaunch) { & (Join-Path $PSScriptRoot 'launch.ps1') }
} finally { Pop-Location }
