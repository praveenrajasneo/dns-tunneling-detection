[CmdletBinding()]
param([Parameter(Mandatory=$true)][string]$Repository, [switch]$Public)
$ErrorActionPreference = 'Stop'
if ($Repository -notmatch '^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$') { throw 'Use owner/repository.' }
Push-Location $PSScriptRoot
try {
    & gh auth status
    if ($LASTEXITCODE -ne 0) { throw 'A working GitHub login is required. Run gh auth login.' }
    & python build_release.py --repository $Repository
    if ($LASTEXITCODE -ne 0) { throw 'Release preparation failed.' }
    $stagePath = (Get-Content (Join-Path $PSScriptRoot 'dist/SOURCE_PATH.txt') -Raw).Trim()
    Push-Location $stagePath
    try {
        & git init -b main
        if ($LASTEXITCODE -ne 0) { throw 'Git initialization failed.' }
        # Explicit allowlist staging: output/ is ignored in development, but only
        # selected measured reports have been copied into this distribution.
        & git add --force --all
        if ($LASTEXITCODE -ne 0) { throw 'Git staging failed.' }
        & git commit -m 'Publish CDN-aware DNS Tunnel Observatory'
        if ($LASTEXITCODE -ne 0) { throw 'Git commit failed. Configure your Git author identity.' }
        $visibility = if ($Public) { '--public' } else { '--private' }
        & gh repo create $Repository $visibility --source . --remote origin --push
        if ($LASTEXITCODE -ne 0) { throw 'Repository creation failed; no existing repository was overwritten.' }
    } finally { Pop-Location }
    Write-Host "Published https://github.com/$Repository" -ForegroundColor Green
    if ($Public) {
        Get-Content (Join-Path $PSScriptRoot 'dist/INSTALL_COMMAND.txt')
    } else {
        Write-Host 'Private repository: the unauthenticated download one-liner is unavailable.'
    }
} finally { Pop-Location }
