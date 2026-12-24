# Runs the installed v2 on the v3 test lesions (training/v3/run_v2_test.py), in a visible window that stays open:
#   powershell -NoExit -ExecutionPolicy Bypass -File training\v3\run_v2.ps1 [-Procs 6]
# Resumable: running it again skips finished lesions. Log: training/data/logs/v2_test_<time>.log
param([int]$Procs = 6)
$Host.UI.RawUI.WindowTitle = "MelanoTrack v2 on the v3 test set (do not close)"
$py = "D:\ml-venv\Scripts\python.exe"
Add-Type -Namespace MelanoTrack -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[void][MelanoTrack.Power]::SetThreadExecutionState(0x80000001)
try {
    & $py -u training\v3\run_v2_test.py --procs $Procs
    if ($LASTEXITCODE -eq 0) { Write-Host "`nv2 finished on every test lesion." -ForegroundColor Green }
    else { Write-Host "`nv2 run STOPPED or incomplete (exit $LASTEXITCODE). Run the same command again to resume." -ForegroundColor Red }
} finally { [void][MelanoTrack.Power]::SetThreadExecutionState(0x80000000) }
