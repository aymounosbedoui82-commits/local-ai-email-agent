<#
.SYNOPSIS
    Starts llama-server with exact required arguments and a 5-rung OOM fallback ladder.
.DESCRIPTION
    Base arguments (every attempt):
        -ctk q8_0 -ctv q8_0 --flash-attn on --host 127.0.0.1 --port 8000 --jinja
        -m .\models\gguf\Qwen2.5-7B-Instruct-Q4_K_M.gguf
    Ladder (stop at first success; -ngl 99 clamps to 28 layers on Qwen2.5-7B,
    so rungs are 20 -> 16 -> 20 -> 16 -> 12):
        (ngl=20,c=8192) -> (16,8192) -> (20,4096) -> (16,4096) -> (12,2048)
    On success writes llama-server.active.json and runs validation
    (/v1/models + a tiny chat completion). Exit code 0 = success, 1 = all failed.
#>
$ErrorActionPreference = "Stop"

$root = $PSScriptRoot
if (-not $root) { $root = (Get-Location).Path }
# The script also ships inside email-agent\ while llama-cpp\ and models\ live at the repo root:
if (-not (Test-Path (Join-Path $root "llama-cpp\llama-server.exe"))) {
    $parent = Split-Path $root -Parent
    if ($parent -and (Test-Path (Join-Path $parent "llama-cpp\llama-server.exe"))) { $root = $parent }
}

$serverExe  = Join-Path $root "llama-cpp\llama-server.exe"
$modelPath  = Join-Path $root "models\gguf\Qwen2.5-7B-Instruct-Q4_K_M.gguf"
$activeJson = Join-Path $root "llama-server.active.json"
$logDir     = Join-Path $root "llama-cpp\logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null

if (-not (Test-Path $serverExe)) { Write-Error "llama-server.exe not found: $serverExe (run Phase 2 setup)"; exit 1 }
if (-not (Test-Path $modelPath)) { Write-Error "Model not found: $modelPath (run Phase 1 download)"; exit 1 }

# ---- exact base arguments (all attempts) --------------------------------
$baseArgs = @(
    "-ctk", "q8_0",
    "-ctv", "q8_0",
    "--flash-attn", "on",
    "--host", "127.0.0.1",
    "--port", "8000",
    "--jinja",
    "-m", $modelPath
)

# ---- fallback ladder -----------------------------------------------------
# 8192 context: the agent's chat turns need system prompt (~1500 tok) +
# tool results (search ~600, attachment ~1900) + generation in ONE window;
# at 4096 the generation was cut mid-tool-call and every turn died.
# Start at 20 GPU layers: on the 6GB RTX 3050, -ngl 24 + c 8192 was still
# too tight -- a long create_draft tool call OOM'd and crashed llama-server.
# 20 layers leaves ~1GB of VRAM for the 8192 KV cache + tool-call generation
# buffers; 16 layers is the next step down. Smaller contexts are the final
# OOM fallback.
$ladder = @(
    @{ ngl = 20; c = 8192 },
    @{ ngl = 16; c = 8192 },
    @{ ngl = 20; c = 4096 },
    @{ ngl = 16; c = 4096 },
    @{ ngl = 12; c = 2048 }
)

function Stop-Llama {
    Stop-Process -Name llama-server -ErrorAction SilentlyContinue | Out-Null
    Start-Sleep -Seconds 3
}

function Test-LogPattern([string[]]$files, [string]$pattern) {
    foreach ($f in $files) {
        if (Test-Path $f) {
            if (Select-String -Path $f -Pattern $pattern -Quiet -ErrorAction SilentlyContinue) { return $true }
        }
    }
    return $false
}

$success   = $false
$attempt   = 0
$outLog    = $null
$errLog    = $null
$run       = $null

foreach ($step in $ladder) {
    $attempt++
    Write-Host "=== Attempt $attempt/$($ladder.Count): -ngl $($step.ngl) -c $($step.c) ==="
    Stop-Llama

    $outLog = Join-Path $logDir "attempt-$attempt.out.log"
    $errLog = Join-Path $logDir "attempt-$attempt.err.log"
    Remove-Item $outLog, $errLog -ErrorAction SilentlyContinue

    $argList = $baseArgs + @("-ngl", "$($step.ngl)", "-c", "$($step.c)")
    $proc = Start-Process -FilePath $serverExe `
        -ArgumentList $argList `
        -WorkingDirectory $root `
        -RedirectStandardOutput $outLog `
        -RedirectStandardError  $errLog `
        -WindowStyle Hidden `
        -PassThru

    $deadline = (Get-Date).AddSeconds(90)
    $failed   = $false
    while ((Get-Date) -lt $deadline) {
        Start-Sleep -Milliseconds 1500
        if (Test-LogPattern @($outLog, $errLog) "server is listening|listening on") { $success = $true; break }
        if (Test-LogPattern @($outLog, $errLog) "out of memory|CUDA error|failed to allocate|cudaMalloc|KVM error") { $failed = $true; break }
        if ($proc.HasExited) { $failed = $true; break }   # crashed before listening
    }
    if ($success) { $run = $step; break }

    Write-Host "Attempt $attempt failed - killing llama-server, moving to next rung."
    Stop-Llama
}

# ---- all rungs exhausted -------------------------------------------------
if (-not $success) {
    Write-Host ""
    Write-Host "ALL 5 LADDER ATTEMPTS FAILED. Final stderr log ($errLog):"
    Write-Host "----------------------------------------------------------------"
    if ($errLog -and (Test-Path $errLog)) { Get-Content $errLog -Tail 80 }
    if ($outLog -and (Test-Path $outLog)) { Write-Host "--- stdout tail ---"; Get-Content $outLog -Tail 40 }
    Write-Host "----------------------------------------------------------------"
    Write-Host "Suggestion: fall back to the WSL2 + vLLM path using the already-downloaded"
    Write-Host "AWQ model at .\models\qwen2.5-7b-awq (vLLM does not run natively on Windows)."
    exit 1
}

# ---- record active configuration ----------------------------------------
$active = [ordered]@{
    ngl       = [int]$run.ngl
    c         = [int]$run.c
    port      = 8000
    timestamp = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ")
}
Set-Content -Path $activeJson -Value ($active | ConvertTo-Json) -Encoding UTF8
# Detach marker: record the PID so stop-llama-server.ps1 can kill exactly this
# process even after the launching shell/session is gone.
if ($proc -and -not $proc.HasExited) {
    Set-Content -Path (Join-Path $root ".llama-server.pid") -Value $proc.Id -Encoding ASCII
}
Write-Host ""
Write-Host "SUCCESS on attempt $attempt (-ngl $($run.ngl) -c $($run.c)); wrote $activeJson (pid $($proc.Id))"

# ---- post-success validation --------------------------------------------
$ready = $false
for ($i = 0; $i -lt 40; $i++) {
    try {
        Invoke-RestMethod -Uri "http://127.0.0.1:8000/health" -TimeoutSec 2 | Out-Null
        $ready = $true; break
    } catch { Start-Sleep -Seconds 1 }
}
if (-not $ready) { Write-Warning "server logged success but /health did not respond"; }

$models  = Invoke-RestMethod -Uri "http://127.0.0.1:8000/v1/models" -TimeoutSec 10
$modelId = $models.data[0].id
Write-Host "GET /v1/models -> model id: $modelId"

$payload = @{ model = "qwen2.5-7b-instruct"; messages = @(@{ role = "user"; content = "Say OK" }); max_tokens = 5 }
try {
    $resp = Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/v1/chat/completions" `
        -ContentType "application/json" -Body ($payload | ConvertTo-Json -Depth 5) -TimeoutSec 180
} catch {
    Write-Host "model 'qwen2.5-7b-instruct' rejected; retrying with reported id '$modelId'"
    $payload.model = $modelId
    $resp = Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/v1/chat/completions" `
        -ContentType "application/json" -Body ($payload | ConvertTo-Json -Depth 5) -TimeoutSec 180
}
Write-Host "POST /v1/chat/completions -> '$($resp.choices[0].message.content)'"
if ($resp.timings -and $resp.timings.predicted_per_second) {
    Write-Host "tokens/second (from response timings): $([math]::Round($resp.timings.predicted_per_second, 1))"
}
$tpsLines = Select-String -Path (Join-Path $logDir "attempt-*.log") -Pattern "tokens per second" -ErrorAction SilentlyContinue
if ($tpsLines) {
    Write-Host "tokens/second (from llama-server logs):"
    $tpsLines | Select-Object -Last 3 | ForEach-Object { Write-Host "  $($_.Line.Trim())" }
}
exit 0
