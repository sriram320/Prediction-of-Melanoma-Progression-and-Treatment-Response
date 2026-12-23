# Overnight run (training/overnight/overnight.py): WP3, WP4, MILK10k + PAD-UFES-20, SCIN, WP2 visit-count test, summary.
# Run from the repository root in a visible window that stays open; run it again to resume (finished steps are skipped):
#   powershell -NoExit -ExecutionPolicy Bypass -File training\overnight\run_overnight.ps1
$Host.UI.RawUI.WindowTitle = "MelanoTrack overnight run (do not close)"
$py = "D:\ml-venv\Scripts\python.exe"
Add-Type -Namespace MelanoTrack -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[void][MelanoTrack.Power]::SetThreadExecutionState(0x80000001)   # keep the laptop awake while this runs
try {
    & $py -u training\overnight\overnight.py
    Write-Host "`nOvernight run finished. Summary: results\overnight_2026-12-24\summary.md. Nothing was pushed." -ForegroundColor Green
} finally {
    [void][MelanoTrack.Power]::SetThreadExecutionState(0x80000000)
}
