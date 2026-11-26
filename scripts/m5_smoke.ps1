# Milestone 5 smoke check: the same 5 utterances, lossy "cloud" without and with the
# fallback ladder, then a dead "cloud" (offline mode). A few minutes in total.
# The "cloud" is the proxy's --fake mode (a canned reply at cloud speed, no local
# compute); the on-device model is the llama.cpp server on 8081. A second local
# server as the cloud would compete with the fallback for this machine's CPU.
param([string[]]$Arms = @("nofallback", "ladder", "offline"))
Set-Location $PSScriptRoot\..
$llm = Start-Process -PassThru -NoNewWindow -FilePath .venv\Scripts\python.exe -ArgumentList "scripts/local_llm.py" -RedirectStandardOutput runs\llm_m5.log -RedirectStandardError runs\llm_m5.err
for ($i = 0; $i -lt 120; $i++) { try { Invoke-WebRequest -UseBasicParsing "http://127.0.0.1:8081/v1/models" -TimeoutSec 2 | Out-Null; break } catch { Start-Sleep 1 } }

function Start-Proxy($proxyArgs, $log) {
    Start-Process -PassThru -NoNewWindow -FilePath .venv\Scripts\python.exe -ArgumentList (@("scripts/shaped_proxy.py", "--fake") + $proxyArgs) -RedirectStandardOutput $log -RedirectStandardError "$log.err"
}
$common = @("--tags", "clean", "--limit", "5", "--log-level", "WARNING")

if ($Arms -contains "nofallback") {
$proxy = Start-Proxy @("--rtt", "0.12", "--stall-p", "0.3", "--stall-secs", "4") "runs\proxy_lossy_a.log"
Start-Sleep 2
$env:OPENAI_BASE_URL = "http://127.0.0.1:8090/v1"; $env:OPENAI_API_KEY = "local"; $env:SVA_OPENAI_MODEL = "local"
.venv\Scripts\python.exe -m sva.harness.run --llm openai --label m5_nofallback @common | Select-String "Voice-to-voice|Timeouts"
Stop-Process -Id $proxy.Id -Force
}
if ($Arms -contains "ladder") {

$proxy = Start-Proxy @("--rtt", "0.12", "--stall-p", "0.3", "--stall-secs", "4") "runs\proxy_lossy_b.log"
Start-Sleep 2
.venv\Scripts\python.exe -m sva.harness.run --llm ladder --label m5_ladder @common | Select-String "Voice-to-voice|Timeouts|Fallback ladder"
Stop-Process -Id $proxy.Id -Force
}
if ($Arms -contains "offline") {

$proxy = Start-Proxy @("--dead") "runs\proxy_dead.log"
Start-Sleep 2
.venv\Scripts\python.exe -m sva.harness.run --llm ladder --label m5_offline @common | Select-String "Voice-to-voice|Timeouts|Fallback ladder"
Stop-Process -Id $proxy.Id -Force
}
Stop-Process -Id $llm.Id -Force
Get-CimInstance Win32_Process -Filter "Name='python.exe'" | ? { $_.CommandLine -match 'local_llm|shaped_proxy' } | % { Stop-Process -Id $_.ProcessId -Force }
