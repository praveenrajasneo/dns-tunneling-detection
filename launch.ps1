[CmdletBinding()]
param([int]$Port = 8501, [switch]$Check)
$ErrorActionPreference = 'Stop'
$projectRoot = $PSScriptRoot
$pythonPath = Join-Path $projectRoot '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $pythonPath)) {
    throw 'Run .\setup.ps1 first to create the project environment.'
}
Push-Location $projectRoot
try {
    if ($Check) {
        & $pythonPath 'app.py' 'doctor'
    } else {
        & $pythonPath 'app.py' 'dashboard' '--port' $Port
    }
    if ($LASTEXITCODE -ne 0) { throw "Application exited with code $LASTEXITCODE" }
} finally { Pop-Location }
