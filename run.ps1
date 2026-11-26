<#
.SYNOPSIS
  Start Prophecy: the local LLM server, then the live WebRTC bot (or a replay).

  powershell -File run.ps1              English, live (http://localhost:7860/client)
  powershell -File run.ps1 -Persian     Persian, live
  powershell -File run.ps1 -Replay      replay the English corpus and print the latency summary
  powershell -File run.ps1 -Replay -Persian

  Cloud keys (DEEPGRAM_API_KEY, ANTHROPIC_API_KEY, CARTESIA_API_KEY) switch each stage to its
  cloud provider when set; without them everything runs on this machine.
#>
param([switch]$Persian, [switch]$Replay)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
if (-not (Test-Path ".venv\Scripts\python.exe")) { throw "not installed yet: run install.ps1 first" }

$llm = $null
if (-not $env:ANTHROPIC_API_KEY) {
    Write-Host "starting the local LLM server (127.0.0.1:8081)"
    $llm = Start-Process -PassThru -NoNewWindow -FilePath .venv\Scripts\python.exe -ArgumentList "scripts/local_llm.py" `
        -RedirectStandardOutput runs_llm_server.log -RedirectStandardError runs_llm_server.err.log
    for ($i = 0; $i -lt 120; $i++) {
        try { Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8081/v1/models -TimeoutSec 2 | Out-Null; break }
        catch { Start-Sleep 1 }
    }
}
if ($Persian) { $env:SVA_LANGUAGE = "fa" }
$env:PYTHONIOENCODING = "utf-8"
try {
    if ($Replay) {
        if ($Persian) { .venv\Scripts\python.exe -m sva.harness.run --corpus corpus\fa --label replay_fa }
        else { .venv\Scripts\python.exe -m sva.harness.run --label replay }
    } else {
        Write-Host "open http://localhost:7860/client (Ctrl+C to stop)"
        .venv\Scripts\python.exe -m sva.bot -t webrtc
    }
} finally {
    if ($llm) { Stop-Process -Id $llm.Id -Force -ErrorAction SilentlyContinue }
}
