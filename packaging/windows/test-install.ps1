# Installs the MSI for this user, checks what it installed and runs the commands, installs it
# again over a bonsaiaid that runs (which it stops first, so that nothing waits for a restart),
# then removes it and checks that nothing of it is left: the files, the Path, the registry, the Run
# key of bonsaiai service install. The release's msi job runs it.
#
#   packaging\windows\test-install.ps1 dist\bonsaiai_v0.6.0_windows_arm64.msi
param([Parameter(Mandatory)] [string]$Msi)
$ErrorActionPreference = 'Stop'
$Msi = (Resolve-Path $Msi).Path
$dir = Join-Path $env:LOCALAPPDATA 'Programs\bonsaiai'
$runKey = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Run'
$log = Join-Path ([IO.Path]::GetTempPath()) 'bonsaiai-msi.log'

function Invoke-Msiexec([string[]]$Arguments) {
    $p = Start-Process msiexec.exe -ArgumentList ($Arguments + @('/qn', '/norestart', '/l*v', "`"$log`"")) -Wait -PassThru
    # 3010: done, but files in use wait for a restart: a bonsaiaid that was not stopped
    if ($p.ExitCode -ne 0) {
        Get-Content $log -Tail 60 | Write-Host
        throw "msiexec $($Arguments -join ' '): exit code $($p.ExitCode) (log: $log)"
    }
}

function Get-UserPath {
    [Environment]::GetEnvironmentVariable('Path', 'User')
}

function Assert-That([bool]$Ok, [string]$What) {
    if (-not $Ok) { throw "failed: $What" }
    Write-Host "ok: $What"
}

function Invoke-Bonsaiai {
    & (Join-Path $dir 'bonsaiai.exe') @args
    if ($LASTEXITCODE) { throw "bonsaiai $($args -join ' '): exit code $LASTEXITCODE" }
}

Invoke-Msiexec @('/i', "`"$Msi`"")
foreach ($f in 'bonsaiai.exe', 'bonsaiai-chat.exe', 'bonsaiai-dev.exe', 'bonsaiaid.exe', 'bonsaiaidw.exe', 'LICENSE', 'licenses\go\LICENSE') {
    Assert-That (Test-Path (Join-Path $dir $f)) "$f installed"
}
if ($env:PROCESSOR_ARCHITECTURE -eq 'ARM64' -and $Msi -match '_arm64\.msi$') {
    Assert-That (Test-Path (Join-Path $dir 'ggml\ggml-hexagon.dll')) "ggml's libraries beside the commands"
}
Assert-That ((Get-UserPath) -split ';' -contains $dir.TrimEnd('\') -or (Get-UserPath) -split ';' -contains "$dir\") 'the user Path has it'
Assert-That ((Get-ItemProperty 'HKCU:\Software\bonsaiai').InstallDir -ne $null) 'InstallDir recorded'
Invoke-Bonsaiai --help | Out-Null

# installed again over a bonsaiaid that runs: it is stopped before its files are replaced
Invoke-Bonsaiai service start
Invoke-Bonsaiai service status
Invoke-Msiexec @('/i', "`"$Msi`"")
Assert-That (-not (Get-Process bonsaiaid -ErrorAction SilentlyContinue)) 'bonsaiaid stopped by the installer'

# removed with a Run key left by bonsaiai service install: it goes too
Invoke-Bonsaiai service install
Assert-That ($null -ne (Get-ItemProperty $runKey).bonsaiaid) 'bonsaiai service install wrote the Run key'
Invoke-Msiexec @('/x', "`"$Msi`"")
Assert-That (-not (Test-Path $dir)) 'the folder removed'
Assert-That (-not ((Get-UserPath) -split ';' | Where-Object { $_.TrimEnd('\') -eq $dir.TrimEnd('\') })) 'the user Path does not have it'
Assert-That (-not (Test-Path 'HKCU:\Software\bonsaiai')) 'the registry key removed'
Assert-That ($null -eq (Get-ItemProperty $runKey).bonsaiaid) 'the Run key removed'
Assert-That (-not (Get-Process bonsaiaid -ErrorAction SilentlyContinue)) 'no bonsaiaid left'
