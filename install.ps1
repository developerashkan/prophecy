<#
.SYNOPSIS
  One-command install of Prophecy: Python, the main venv, the two side venvs, every model,
  the replay corpora, and a test run.

.DESCRIPTION
  powershell -ExecutionPolicy Bypass -File install.ps1

  Safe to run again: each step skips what is already in place.

    -SkipCorpus   do not synthesize the replay corpora (about 2 minutes)
    -SkipTests    do not run the unit tests at the end
    -NoPersian    skip the Persian side venvs and models (English only)

  Needs Windows and an internet connection. Installs uv (Astral's Python manager) if it is
  missing; uv then fetches Python 3.12 by itself. About 10 GB of disk for models and venvs.

  The Persian voice (Cilla) is gated on Hugging Face. Request access at
  https://huggingface.co/mehdi-hf/cilla-lite and https://huggingface.co/mehdi-hf/cilla-mini,
  run  .venv\Scripts\hf.exe auth login  once, then run this script again. Everything else
  installs without an account.
#>
param([switch]$SkipCorpus, [switch]$SkipTests, [switch]$NoPersian)

# Native tools (uv) print progress on stderr; PowerShell 5.1 would treat that as an error
# under "Stop". Every step checks $LASTEXITCODE itself instead.
$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot
$torchIndex = @("--index-url", "https://download.pytorch.org/whl/cpu", "--extra-index-url", "https://pypi.org/simple",
                "--index-strategy", "unsafe-best-match")
$warnings = @()

function Step($n, $text) { Write-Host "`n[$n] $text" -ForegroundColor Cyan }

# 1. uv ------------------------------------------------------------------------------------
Step 1 "uv (Python manager)"
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "uv not found; installing it from astral.sh"
    powershell -ExecutionPolicy Bypass -c "irm https://astral.sh/uv/install.ps1 | iex"
    $env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
    if (-not (Get-Command uv -ErrorAction SilentlyContinue)) { throw "uv install failed; see https://docs.astral.sh/uv/" }
}
uv --version

# 2. main venv -----------------------------------------------------------------------------
Step 2 "main environment (.venv): Pipecat, llama.cpp server, Moonshine, Piper, Kokoro"
uv sync
if ($LASTEXITCODE -ne 0) { throw "uv sync failed" }

# 3. side venvs ----------------------------------------------------------------------------
function SideVenv($name) {
    $dir = Join-Path $PSScriptRoot "envs\$name"
    $py = Join-Path $dir ".venv\Scripts\python.exe"
    New-Item -ItemType Directory -Force $dir | Out-Null
    if (-not (Test-Path $py)) { uv venv --python 3.12 (Join-Path $dir ".venv") | Out-Null }
    uv pip install --quiet --python $py -r (Join-Path $PSScriptRoot "requirements\$name.txt") @torchIndex
    if ($LASTEXITCODE -ne 0) { throw "installing envs\$name failed" }
    Write-Host "envs\$name ready"
}
if (-not $NoPersian) {
    Step 3 "side environments with PyTorch: envs\fa_asr (Persian STT, tone), envs\cilla (Persian voice)"
    SideVenv "fa_asr"
    SideVenv "cilla"
} else {
    Step 3 "side environments skipped (-NoPersian)"
}

# 4. models --------------------------------------------------------------------------------
Step 4 "models (LLM, STT, TTS voices, Persian, tone)"
uv run python scripts/prefetch_models.py
switch ($LASTEXITCODE) {
    0 { }
    2 { $warnings += "Persian voice (Cilla) not downloaded: it is gated. See the message above, then run install.ps1 again." }
    default { throw "model download failed (see above)" }
}

# 5. corpora -------------------------------------------------------------------------------
if (-not $SkipCorpus) {
    Step 5 "replay corpora (synthetic speech)"
    foreach ($c in @(@("en", ""), @("en_overlap", "overlap"), @("en_tutor", "tutor"), @("fa", "fa"))) {
        if (Test-Path "corpus\$($c[0])\manifest.json") { Write-Host "corpus\$($c[0]) present"; continue }
        if ($c[1]) { uv run python -m sva.harness.corpus $c[1] } else { uv run python -m sva.harness.corpus }
        if ($LASTEXITCODE -ne 0) { $warnings += "corpus $($c[0]) failed to build" }
    }
} else {
    Step 5 "corpora skipped (-SkipCorpus)"
}

# 6. tests ---------------------------------------------------------------------------------
if (-not $SkipTests) {
    Step 6 "unit tests"
    uv run pytest -q
    if ($LASTEXITCODE -ne 0) { throw "tests failed" }
}

Write-Host "`nInstalled." -ForegroundColor Green
foreach ($w in $warnings) { Write-Host "warning: $w" -ForegroundColor Yellow }
Write-Host @"

Talk to it (needs a microphone; opens http://localhost:7860/client):
  powershell -File run.ps1              English
  powershell -File run.ps1 -Persian     Persian

Replay benchmark (no microphone needed):
  powershell -File run.ps1 -Replay
"@
