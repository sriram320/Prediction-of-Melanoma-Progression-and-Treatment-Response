# The quick check's classifier outputs, in a visible window. Resumable: run it again and it skips finished photos.
#   powershell -NoExit -ExecutionPolicy Bypass -File training\quickcheck\run_embed.ps1
$Host.UI.RawUI.WindowTitle = "MelanoTrack quick check: photo features (do not close)"
Set-Location (Resolve-Path (Join-Path $PSScriptRoot "..\.."))
Add-Type -Namespace Mt -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
[void][Mt.Power]::SetThreadExecutionState(2147483649)   # no sleep while this window works
try { & backend\.venv\Scripts\python.exe training\quickcheck\quick.py embed }
finally { [void][Mt.Power]::SetThreadExecutionState(2147483648) }
if ($LASTEXITCODE -eq 0) { Write-Host "Finished. You can close this window." -ForegroundColor Green } else { Write-Host "Stopped with an error." -ForegroundColor Red }
