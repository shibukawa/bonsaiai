# Builds the MSI of Bonsai AI Engine for x64 or arm64 (bonsaiai.wxs) into -Out, on Windows with WiX 5:
#
#   dotnet tool install --global wix --version 5.0.2
#   wix extension add --global WixToolset.Util.wixext/5.0.2
#   packaging\windows\build.ps1 -Arch arm64 -Version v0.6.0
#
# -Stage is the folder of what it installs, as the release's build job stages it (the commands,
# bonsaiaidw.exe built as a program for windows, licenses, and on arm64 ggml with GenieX's
# libraries). Without it the folder is made here from this checkout, with Go (and bash, which
# Git for Windows has, for the licenses). -Version is the release's (v0.6.0, v0.6.0-rc.1, the
# pseudo-version of a commit after a tag); the MSI's is its three numbers. The MSI is not signed.
# It writes the MSI's path.
param(
    [ValidateSet('x64', 'arm64')]
    [string]$Arch = $(if ($env:PROCESSOR_ARCHITECTURE -eq 'ARM64') { 'arm64' } else { 'x64' }),
    [string]$Version = 'v0.0.0',
    [string]$Stage = '',
    [string]$Out = 'dist'
)
$ErrorActionPreference = 'Stop'

function Invoke-Checked {
    $cmd, $rest = $args
    & $cmd @rest
    if ($LASTEXITCODE) { throw "$cmd failed: $LASTEXITCODE" }
}

# Git for Windows's bash, for packaging/licenses.sh: not the bash.exe of System32, which is WSL's
function Find-GitBash {
    $git = Get-Command git -ErrorAction SilentlyContinue
    $cands = @()
    if ($git) {
        $top = Split-Path (Split-Path $git.Source)
        $cands += (Join-Path $top 'bin\bash.exe'), (Join-Path $top 'usr\bin\bash.exe')
    }
    $cands += "$env:ProgramFiles\Git\bin\bash.exe"
    foreach ($c in $cands) { if (Test-Path $c) { return $c } }
    throw 'no bash of Git for Windows (packaging/licenses.sh needs one)'
}

# MSI versions are three numbers below 256.256.65536
if ($Version -notmatch '^v?(\d+)\.(\d+)\.(\d+)') { throw "-Version ${Version}: not vX.Y.Z" }
$msiVersion = "$($Matches[1]).$($Matches[2]).$($Matches[3])"
$name = 'bonsaiai_' + $Version + '_windows_' + $Arch

$root = Resolve-Path "$PSScriptRoot\..\.."
New-Item -ItemType Directory -Force $Out | Out-Null
$Out = Resolve-Path $Out
Push-Location $root
try {
    if (-not $Stage) {
        $Stage = Join-Path $root "packaging\windows\_stage-$Arch"
        if (Test-Path $Stage) { Remove-Item -Recurse -Force $Stage }
        New-Item -ItemType Directory -Force $Stage | Out-Null
        $goarch = @{ x64 = 'amd64'; arm64 = 'arm64' }[$Arch]
        $env:GOOS = 'windows'
        $env:GOARCH = $goarch
        $env:CGO_ENABLED = '0'
        try {
            Invoke-Checked go build -trimpath -ldflags '-s -w' -o "$Stage/" ./cmd/...
            Invoke-Checked go build -trimpath -ldflags '-s -w -H windowsgui' -o "$Stage/" ./cmd/bonsaiaidw
            Invoke-Checked (Find-GitBash) packaging/licenses.sh "$($Stage -replace '\\', '/')/licenses" | Out-Null
        } finally {
            Remove-Item Env:GOOS, Env:GOARCH, Env:CGO_ENABLED
        }
        Copy-Item LICENSE, README.md, README.ja.md $Stage
        if ($Arch -eq 'arm64') {
            Invoke-Checked go run ./tools/ggml/bundle -dir "$Stage\ggml"
        }
    }
    $Stage = Resolve-Path $Stage
    foreach ($f in 'bonsaiai.exe', 'bonsaiaid.exe', 'bonsaiaidw.exe', 'LICENSE') {
        if (-not (Test-Path (Join-Path $Stage $f))) { throw "$Stage has no $f" }
    }

    $msi = Join-Path $Out "$name.msi"
    Invoke-Checked wix build -arch $Arch -ext WixToolset.Util.wixext `
        -d "Version=$msiVersion" -d "Stage=$Stage" `
        -o $msi packaging\windows\bonsaiai.wxs
    # wix leaves the debug symbols beside it
    Remove-Item -ErrorAction SilentlyContinue (Join-Path $Out "$name.wixpdb")
    Write-Output $msi
} finally {
    Pop-Location
}
