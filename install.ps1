[CmdletBinding()]
param(
    [string]$Repository = '',
    [string]$Ref = 'main',
    [string]$InstallDir = (Join-Path $env:LOCALAPPDATA 'DNS-Tunnel-Observatory'),
    [switch]$RFOnly,
    [switch]$NoLaunch
)
$ErrorActionPreference = 'Stop'
# The publisher replaces this marker in the release copy only.
if (-not $Repository) { $Repository = '__REPOSITORY__' }
if ($Repository -notmatch '^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$') {
    throw 'Specify -Repository owner/repository, or use the installer from a published release.'
}
if ($Ref -notmatch '^[A-Za-z0-9_.-]+$') { throw 'Ref must be a simple branch, tag or commit.' }
if (Test-Path -LiteralPath $InstallDir) {
    throw "Install directory already exists: $InstallDir. Choose a new -InstallDir to preserve your models and logs."
}
$downloadRoot = Join-Path ([IO.Path]::GetTempPath()) ('dns-observatory-' + [guid]::NewGuid())
New-Item -ItemType Directory -Path $downloadRoot | Out-Null
Write-Host '[1/3] Downloading project from GitHub' -ForegroundColor Cyan
$archivePath = Join-Path $downloadRoot 'project.zip'
Invoke-WebRequest -Uri "https://github.com/$Repository/archive/$Ref.zip" -OutFile $archivePath
Write-Host '[2/3] Extracting application' -ForegroundColor Cyan
Expand-Archive -LiteralPath $archivePath -DestinationPath $downloadRoot
$sourceFolder = @(Get-ChildItem -LiteralPath $downloadRoot -Directory)
if ($sourceFolder.Count -ne 1) { throw 'Unexpected archive structure.' }
if (-not (Test-Path -LiteralPath (Join-Path $sourceFolder[0].FullName 'setup.ps1'))) {
    throw 'The downloaded archive does not contain the application setup.'
}
$parentDir = Split-Path -Parent ([IO.Path]::GetFullPath($InstallDir))
New-Item -ItemType Directory -Force -Path $parentDir | Out-Null
Move-Item -LiteralPath $sourceFolder[0].FullName -Destination $InstallDir
Write-Host '[3/3] Starting numbered setup' -ForegroundColor Cyan
& (Join-Path $InstallDir 'setup.ps1') -RFOnly:$RFOnly -NoLaunch:$NoLaunch
