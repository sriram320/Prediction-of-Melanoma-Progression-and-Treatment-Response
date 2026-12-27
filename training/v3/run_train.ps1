# Model v3 training (training/v3/PROTOCOL.md): stage 1 cross-validation, members, stage 2, calibration rules.
# Run from the repository root in a visible window that stays open:
#   powershell -NoExit -ExecutionPolicy Bypass -File training\v3\run_train.ps1
# Reads training and calibration lesions only. Writes training/v3/frozen.json, training/v3/cv_stage1.csv and the
# model files in training/data/v3/model (git-ignored). The log is in training/data/logs/train_<time>.log.
$Host.UI.RawUI.WindowTitle = "MelanoTrack v3: training (do not close)"
$py = "D:\ml-venv\Scripts\python.exe"
Add-Type -Namespace MelanoTrack -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[void][MelanoTrack.Power]::SetThreadExecutionState(0x80000001)   # keep the laptop awake while this runs
try {
    & $py -u training\v3\train.py
    if ($LASTEXITCODE -eq 0) { Write-Host "`nTraining finished. frozen.json is written. No test lesion was read." -ForegroundColor Green }
    else { Write-Host "`nTraining STOPPED (exit $LASTEXITCODE). Nothing is frozen. See the log in training\data\logs." -ForegroundColor Red }
} finally {
    [void][MelanoTrack.Power]::SetThreadExecutionState(0x80000000)
}
