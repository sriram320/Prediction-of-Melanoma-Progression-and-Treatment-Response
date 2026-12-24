# WP5 (training/wp5/PROTOCOL.md): the development-half images through v2's image checks, as the website runs them.
# Run from the repository root in a visible window that stays open; run it again to resume:
#   powershell -NoExit -ExecutionPolicy Bypass -File training\wp5\run_wp5.ps1
param([int]$Procs = 5)
$Host.UI.RawUI.WindowTitle = "MelanoTrack WP5: unfamiliar-image check (do not close)"
Add-Type -Namespace MelanoTrack -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[void][MelanoTrack.Power]::SetThreadExecutionState(0x80000001)   # keep the laptop awake while this runs
try {
    & backend\.venv\Scripts\python.exe -u training\wp5\check.py --procs $Procs
    if ($LASTEXITCODE -eq 0) { & D:\ml-venv\Scripts\python.exe -u training\wp5\report.py }
    if ($LASTEXITCODE -eq 0) { Write-Host "`nWP5 finished. Results in results\wp5_2026-12-24. The test half was not read." -ForegroundColor Green }
    else { Write-Host "`nWP5 STOPPED (exit $LASTEXITCODE). Run the same command again to resume; see training\data\logs." -ForegroundColor Red }
} finally {
    [void][MelanoTrack.Power]::SetThreadExecutionState(0x80000000)
}
