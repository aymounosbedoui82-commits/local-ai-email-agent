<#
.SYNOPSIS
    Backup the email-agent project: source code + configs (NO secrets).

.DESCRIPTION
    Creates backups\email-agent-backup-YYYY-MM-DD.zip containing only the
    whitelisted project files. Directories NOT in the whitelist are never
    added, and a second guard refuses to add anything matching the critical
    exclusions below.

    CRITICAL EXCLUSIONS (never in the zip):
        .venv/  models/  llama-cpp/  credentials/  .env  __pycache__/

    Secrets (.env, credentials/) must be backed up separately and securely:
    see restore.md.

.EXAMPLE
    .\backup.ps1
#>
$ErrorActionPreference = 'Stop'

$projectRoot = $PSScriptRoot
if (-not $projectRoot) { $projectRoot = (Get-Location).Path }
Set-Location $projectRoot

# ---- WHITELIST: only these directories/files are ever added --------------
$include = @(
    'src'
    'tests'
    'app.py'
    'pyproject.toml'
    'README.md'
    'docker-compose.yml'
    'start-llama-server.ps1'
    'stop-llama-server.ps1'
    'llama-server.active.json'   # optional: present only when the LLM server ran
    '.env.example'
)

# ---- CRITICAL EXCLUSIONS (defense-in-depth guard) ------------------------
$excludeDirs  = @('.venv', 'models', 'llama-cpp', 'credentials', '__pycache__')
$excludeFiles = @('.env')        # exact file name only (.env.example is kept)

# ---- prepare output -----------------------------------------------------
$backupDir = Join-Path $projectRoot 'backups'
if (-not (Test-Path $backupDir)) {
    New-Item -ItemType Directory -Path $backupDir | Out-Null
}

$stamp     = Get-Date -Format 'yyyy-MM-dd'
$zipPath   = Join-Path $backupDir "email-agent-backup-$stamp.zip"
if (Test-Path $zipPath) { Remove-Item $zipPath -Force }   # same-day rerun -> overwrite

Add-Type -AssemblyName System.IO.Compression
Add-Type -AssemblyName System.IO.Compression.FileSystem

$added  = 0
$skipped = @()

$zip = [System.IO.Compression.ZipFile]::Open(
    $zipPath, [System.IO.Compression.ZipArchiveMode]::Create
)
try {
    foreach ($item in $include) {
        $full = Join-Path $projectRoot $item
        if (-not (Test-Path $full)) {
            $skipped += "$item (not found)"
            continue
        }

        # Collect files: a single file, or every file inside a directory.
        if (Test-Path $full -PathType Container) {
            $files = Get-ChildItem -Path $full -Recurse -File -Force
        } else {
            $files = @(Get-Item -Path $full -Force)
        }

        foreach ($f in $files) {
            $rel = $f.FullName.Substring($projectRoot.Length).TrimStart('\', '/') -replace '\\', '/'
            $segments = $rel -split '/'

            # Guard 1: skip any file under an excluded directory
            # (e.g. src/**/__pycache__/**, or a stray .venv inside a dir).
            $bad = $false
            foreach ($seg in $segments[0..([Math]::Max(0, $segments.Length - 2))]) {
                if ($excludeDirs -contains $seg) { $bad = $true; break }
            }
            # Guard 2: skip excluded file name (leaf) -- '.env.example' != '.env'.
            if ($excludeFiles -contains $segments[-1]) { $bad = $true }

            if ($bad) {
                $skipped += "$rel (excluded)"
                continue
            }

            [System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile(
                $zip, $f.FullName, $rel
            ) | Out-Null
            $added++
        }
    }
}
finally {
    $zip.Dispose()
}

# ---- VERIFICATION: reopen the zip and HARD-FAIL if any exclusion leaked --
$leaked = @()
$check = [System.IO.Compression.ZipFile]::OpenRead($zipPath)
try {
    foreach ($entry in $check.Entries) {
        $segs = $entry.FullName -split '/'
        foreach ($seg in $segs[0..([Math]::Max(0, $segs.Length - 2))]) {
            if ($excludeDirs -contains $seg) { $leaked += $entry.FullName; break }
        }
        if ($excludeFiles -contains $segs[-1]) { $leaked += $entry.FullName }
    }
}
finally {
    $check.Dispose()
}
if ($leaked.Count -gt 0) {
    Remove-Item $zipPath -Force -ErrorAction SilentlyContinue
    throw "BACKUP ABORTED - excluded content found in zip: $($leaked -join ', ')"
}

if ($added -eq 0) {
    Remove-Item $zipPath -Force -ErrorAction SilentlyContinue
    throw "Backup failed: no files were added."
}

$size = (Get-Item $zipPath).Length
$sizeStr = if ($size -ge 1MB) { "{0:N2} MB" -f ($size / 1MB) } else { "{0:N0} KB" -f ($size / 1KB) }

Write-Host ""
Write-Host "BACKUP OK: $zipPath" -ForegroundColor Green
Write-Host "  files : $added"
Write-Host "  size  : $sizeStr ($size bytes)"
if ($skipped.Count -gt 0) {
    Write-Host "  note  : skipped (not present): $($skipped -join ', ')" -ForegroundColor Yellow
}
Write-Host "  NOT included (by design): .venv, models/, llama-cpp/, credentials/, .env, __pycache__/" -ForegroundColor DarkGray
