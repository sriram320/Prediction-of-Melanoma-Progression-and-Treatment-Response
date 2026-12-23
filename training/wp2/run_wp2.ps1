# WP2 (training/wp2/PROTOCOL.md): stage 1 with and without clinical inputs, shortcut checks, SHAP.
# Run from the repository root in a visible window that stays open:
#   powershell -NoExit -ExecutionPolicy Bypass -File training\wp2\run_wp2.ps1
# Reads pool C and, for SHAP only, the scored calibration lesions. No test lesion is read; nothing frozen is written.
# Results: results/wp2_2026-12-23/. Log: training/data/logs/wp2_<time>.log.
$Host.UI.RawUI.WindowTitle = "MelanoTrack WP2: clinical inputs and SHAP (do not close)"
$py = "D:\ml-venv\Scripts\python.exe"
Add-Type -Namespace MelanoTrack -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[void][MelanoTrack.Power]::SetThreadExecutionState(0x80000001)   # keep the laptop awake while this runs
try {
    & $py -u training\wp2\compare.py
    if ($LASTEXITCODE -eq 0) { Write-Host "`nWP2 finished. Results are in results\wp2_2026-12-23. No test lesion was read." -ForegroundColor Green }
    else { Write-Host "`nWP2 STOPPED (exit $LASTEXITCODE). See the log in training\data\logs." -ForegroundColor Red }
} finally {
    [void][MelanoTrack.Power]::SetThreadExecutionState(0x80000000)
}
