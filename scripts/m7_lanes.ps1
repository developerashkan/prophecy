# Milestone 7 check: the same 5 utterances with the side lanes off, then on (tone hints +
# wellbeing shadow channel + safety scripts). Compare core latency per stage.
Set-Location $PSScriptRoot\..
$llm = Start-Process -PassThru -NoNewWindow -FilePath .venv\Scripts\python.exe -ArgumentList "scripts/local_llm.py" -RedirectStandardOutput runs\llm_m7.log -RedirectStandardError runs\llm_m7.err
for ($i = 0; $i -lt 120; $i++) { try { Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8081/v1/models -TimeoutSec 2 | Out-Null; break } catch { Start-Sleep 1 } }
$common = @("--tags", "clean", "--limit", "5", "--log-level", "WARNING")
.venv\Scripts\python.exe -m sva.harness.run --label m7_off --tone off --wellbeing off @common | Select-String "Voice-to-voice|Background"
.venv\Scripts\python.exe -m sva.harness.run --label m7_on --tone on --wellbeing on @common | Select-String "Voice-to-voice|Background"
Stop-Process -Id $llm.Id -Force
