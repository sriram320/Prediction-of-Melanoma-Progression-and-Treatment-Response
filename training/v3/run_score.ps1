# Scores the v3 test lesions ONCE with the frozen model (training/v3/score_test.py), in a visible window that stays open:
#   powershell -NoExit -ExecutionPolicy Bypass -File training\v3\run_score.ps1
# The script refuses to run if training/data/v3/test_scores_v3.csv already exists. Log: training/data/logs/score_test_<time>.log
$Host.UI.RawUI.WindowTitle = "MelanoTrack v3: scoring the test set once (do not close)"
$py = "D:\ml-venv\Scripts\python.exe"
Add-Type -Namespace MelanoTrack -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[void][MelanoTrack.Power]::SetThreadExecutionState(0x80000001)
try {
    & $py -u training\v3\score_test.py
    if ($LASTEXITCODE -eq 0) { Write-Host "`nTest set scored once with the frozen v3." -ForegroundColor Green }
    else { Write-Host "`nScoring STOPPED (exit $LASTEXITCODE). See the log in training\data\logs." -ForegroundColor Red }
} finally { [void][MelanoTrack.Power]::SetThreadExecutionState(0x80000000) }
