<#
.SYNOPSIS
    Starts watcher.py (15-minute email watcher with desktop notifications).

.DESCRIPTION
    By default the watcher runs in the BACKGROUND, silently, with output
    redirected to logs\watcher.log and logs\watcher.err.log. A second run
    detects the existing watcher and does not start a duplicate.

    Use -Foreground to run it in the current / a dedicated terminal window:
        cd C:\path\to\local-ai-email-agent
        .\.venv\Scripts\Activate.ps1
        python watcher.py
    (the venv python is invoked directly below -- same effect, no policy issues)

    The watcher only creates drafts; it never sends email automatically.
#>
param([switch]$Foreground)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not $root) { $root = (Get-Location).Path }
Set-Location $root

$python = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    throw "Virtualenv python not found: $python"
}

if ($Foreground) {
    & $python -u (Join-Path $root "watcher.py")
    exit $LASTEXITCODE
}

# Do not start two watchers against the same mailbox.
$existing = Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
    Where-Object { $_.CommandLine -like "*watcher.py*" }
if ($existing) {
    $ids = ($existing | ForEach-Object { $_.ProcessId }) -join ", "
    Write-Host "Watcher already running (pid $ids). Nothing started."
    exit 0
}

$logDir = Join-Path $root "logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$outLog = Join-Path $logDir "watcher.log"
$errLog = Join-Path $logDir "watcher.err.log"

$proc = Start-Process -FilePath $python `
    -ArgumentList @("-u", "watcher.py") `
    -WorkingDirectory $root `
    -RedirectStandardOutput $outLog `
    -RedirectStandardError $errLog `
    -WindowStyle Hidden `
    -PassThru

Write-Host "Watcher started (pid $($proc.Id))."
Write-Host "Output: $outLog"
Write-Host "Errors: $errLog"
Write-Host "Stop it with: Stop-Process -Id $($proc.Id)"
