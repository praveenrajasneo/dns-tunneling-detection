& {
    $ErrorActionPreference = 'Stop'
    $release = 'https://github.com/praveenrajasneo/dns-tunneling-detection/releases/download/windows-v1.0.0'
    $installer = Join-Path ([IO.Path]::GetTempPath()) ('DNS-Tunnel-Observatory-Setup-' + [guid]::NewGuid() + '.exe')
    $checksum = [IO.Path]::ChangeExtension($installer, '.sha256')
    try {
        Invoke-WebRequest -UseBasicParsing -Uri "$release/DNS-Tunnel-Observatory-Setup.sha256" -OutFile $checksum
        $expected = [IO.File]::ReadAllText($checksum).Trim()
        if ($expected -notmatch '^[0-9a-fA-F]{64}$') { throw 'The release checksum is invalid.' }
        Invoke-WebRequest -UseBasicParsing -Uri "$release/DNS-Tunnel-Observatory-Setup.exe" -OutFile $installer
        if ((Get-FileHash -LiteralPath $installer -Algorithm SHA256).Hash -ne $expected) {
            throw 'The installer did not match the release checksum.'
        }
        & $installer
        if ($LASTEXITCODE -ne 0) { throw "Desktop setup exited with code $LASTEXITCODE." }
    } finally {
        foreach ($path in @($installer, $checksum)) {
            if (Test-Path -LiteralPath $path) { Remove-Item -LiteralPath $path }
        }
    }
}
