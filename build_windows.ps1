[CmdletBinding()]
param(
    [switch]$IncludeLocalModels,
    [string]$InstallerPath = 'dist\DNS-Tunnel-Observatory-Setup.exe'
)

$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    $framework = Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319'
    $compiler = Join-Path $framework 'csc.exe'
    if (-not (Test-Path -LiteralPath $compiler)) { throw 'The Windows .NET Framework compiler is required.' }
    & python build_release.py
    if ($LASTEXITCODE -ne 0) { throw 'Source packaging failed.' }
    $stage = (Get-Content -LiteralPath 'dist/SOURCE_PATH.txt' -Raw).Trim()
    $launcher = Join-Path $stage 'DNS-Tunnel-Observatory.exe'
    $launcherSource = Join-Path $PSScriptRoot 'windows\Launcher.cs'
    & $compiler /nologo /target:winexe /optimize+ /r:System.Windows.Forms.dll /r:System.Drawing.dll "/out:$launcher" $launcherSource
    if ($LASTEXITCODE -ne 0) { throw 'Desktop launcher compilation failed.' }
    if ($IncludeLocalModels) {
        $target = Join-Path $stage 'models'
        New-Item -ItemType Directory -Path $target | Out-Null
        foreach ($name in @('random_forest.pkl', 'scaler.pkl', 'lstm_model.keras', 'meta.json')) {
            Copy-Item -LiteralPath (Join-Path 'models' $name) -Destination $target
        }
    }
    $payload = Join-Path $stage '..\desktop-payload.zip'
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    if (Test-Path -LiteralPath $payload) { Remove-Item -LiteralPath $payload }
    [IO.Compression.ZipFile]::CreateFromDirectory($stage, $payload, [IO.Compression.CompressionLevel]::Optimal, $false)
    $installer = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($InstallerPath)
    $installerSource = Join-Path $PSScriptRoot 'windows\Installer.cs'
    try {
        & $compiler /nologo /target:exe /optimize+ /r:System.IO.Compression.dll /r:System.IO.Compression.FileSystem.dll "/resource:$payload,app.zip" "/out:$installer" $installerSource
        if ($LASTEXITCODE -ne 0) { throw 'Windows installer compilation failed.' }
    } finally { Remove-Item -LiteralPath $payload }
    Get-FileHash -LiteralPath $installer -Algorithm SHA256
} finally { Pop-Location }
