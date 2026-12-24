# WP5 rejector on PAD-UFES-20 (frozen model, scored once). Run again to resume.
#   powershell -NoExit -ExecutionPolicy Bypass -File training\wp5\run_pad.ps1
$Host.UI.RawUI.WindowTitle = "MelanoTrack WP5 PAD-UFES check (do not close)"
Add-Type -Namespace MelanoTrack -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[void][MelanoTrack.Power]::SetThreadExecutionState(0x80000001)
try {
    & D:\ml-venv\Scripts\python.exe -u training\wp5\pad.py list
    if ($LASTEXITCODE -eq 0) { & backend\.venv\Scripts\python.exe -u training\wp5\pad.py score }
    if ($LASTEXITCODE -eq 0) { Write-Host "`nFinished. Results in results\wp5_2026-12-24\rejector_padufes.md." -ForegroundColor Green }
    else { Write-Host "`nSTOPPED (exit $LASTEXITCODE). See training\data\logs\wp5_rejector.log." -ForegroundColor Red }
} finally {
    [void][MelanoTrack.Power]::SetThreadExecutionState(0x80000000)
}
