# Stops llama-server cleanly: prefers the PID recorded by start-llama-server.ps1
# (.llama-server.pid) so it works even after the launching shell is gone,
# then falls back to killing by process name. Also clears the active-config marker.
$roots = @($PSScriptRoot, (Split-Path $PSScriptRoot -Parent)) | Where-Object { $_ }

foreach ($r in $roots) {
    $pidFile = Join-Path $r ".llama-server.pid"
    if (Test-Path $pidFile) {
        $procId = (Get-Content $pidFile -Raw -ErrorAction SilentlyContinue).Trim()
        if ($procId -match '^\d+$') {
            $p = Get-Process -Id ([int]$procId) -ErrorAction SilentlyContinue
            if ($p -and $p.ProcessName -eq "llama-server") {
                Stop-Process -Id ([int]$procId) -Force -ErrorAction SilentlyContinue
                Write-Host "llama-server (pid $procId) stopped."
            } else {
                Write-Host "pid $procId no longer running (or not llama-server); skipping."
            }
        }
        Remove-Item $pidFile -Force -ErrorAction SilentlyContinue
    }
}

# Fallback / belt-and-braces: by name.
Stop-Process -Name llama-server -Force -ErrorAction SilentlyContinue | Out-Null

foreach ($r in $roots) {
    $active = Join-Path $r "llama-server.active.json"
    if (Test-Path $active) { Remove-Item $active -Force }
}
Write-Host "llama-server stopped."
