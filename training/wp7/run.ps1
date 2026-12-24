# WP7: scores the UQ lesions once (training/wp7/run.py), in a visible window that stays open. From the repository root:
#   powershell -NoExit -ExecutionPolicy Bypass -File training\wp7\run.ps1 [-Procs 7]
# Resumable: running it again skips finished lesions. Log: training/data/logs/wp7_uq_<time>.log
param([int]$Procs = 7)
$Host.UI.RawUI.WindowTitle = "MelanoTrack WP7: UQ false-alarm test (do not close)"
Add-Type -Namespace MelanoTrack -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[void][MelanoTrack.Power]::SetThreadExecutionState([uint32]2147483649)
try {
    & "D:\ml-venv\Scripts\python.exe" -u training\wp7\run.py --procs $Procs
    if ($LASTEXITCODE -eq 0) { Write-Host "`nEvery lesion is scored. You can close this window." -ForegroundColor Green }
    else { Write-Host "`nSTOPPED or incomplete (exit $LASTEXITCODE). Run the same command again to resume." -ForegroundColor Red }
} finally { [void][MelanoTrack.Power]::SetThreadExecutionState([uint32]2147483648) }
