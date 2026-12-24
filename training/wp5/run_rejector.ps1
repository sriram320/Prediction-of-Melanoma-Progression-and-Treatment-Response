# WP5 rejector (training/wp5/PROTOCOL_rejector.md): sample, embeddings, fit and freeze, commit the freeze, score once.
#   powershell -NoExit -ExecutionPolicy Bypass -File training\wp5\run_rejector.ps1
$Host.UI.RawUI.WindowTitle = "MelanoTrack WP5 rejector (do not close)"
$ml = "D:\ml-venv\Scripts\python.exe"; $be = "backend\.venv\Scripts\python.exe"; $s = "training\wp5\rejector.py"
Add-Type -Namespace MelanoTrack -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[void][MelanoTrack.Power]::SetThreadExecutionState(0x80000001)
function Step($exe, $what) { & $exe -u $s @what; if ($LASTEXITCODE -ne 0) { throw "step $what failed (exit $LASTEXITCODE)" } }
try {
    if (-not (Test-Path training\data\wp5\rejector_sample.csv)) { Step $ml @("pick") }
    Step $be @("embed")
    if (-not (Test-Path training\wp5\frozen_rejector.json)) { Step $ml @("fit") }
    git add training/wp5/frozen_rejector.json
    git diff --cached --quiet; if ($LASTEXITCODE -ne 0) { git commit -q -m "WP5 rejector frozen (C, cut-off, checksum) before the test half is scored" }
    git log --oneline -1
    Step $be @("score")
    Write-Host "`nRejector finished. Results in results\wp5_2026-12-24\rejector_test.md." -ForegroundColor Green
} catch {
    Write-Host "`nSTOPPED: $_  See training\data\logs\wp5_rejector.log." -ForegroundColor Red
} finally {
    [void][MelanoTrack.Power]::SetThreadExecutionState(0x80000000)
}
