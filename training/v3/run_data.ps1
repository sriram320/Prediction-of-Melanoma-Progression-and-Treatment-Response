# Model v3, data steps: download every serial ISIC image, then measure every lesion. Both steps are resumable:
# running this script again skips finished images and lesions.
#   powershell -NoExit -ExecutionPolicy Bypass -File training\v3\run_data.ps1 [-Procs 4]
# Keeps the laptop awake (not the screen) only while the steps run; logs go to training\data\logs\.
param([int]$Procs = 4)
$root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
Set-Location $root
$py = "D:\ml-venv\Scripts\python.exe"
$host.UI.RawUI.WindowTitle = "MelanoTrack v3: download and measurement (do not close)"

Add-Type -Namespace MelanoTrack -Name Power -MemberDefinition @'
[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);
'@
$ES_CONTINUOUS = [uint32]"0x80000000"
$ES_SYSTEM_REQUIRED = [uint32]"0x00000001"
[void][MelanoTrack.Power]::SetThreadExecutionState($ES_CONTINUOUS -bor $ES_SYSTEM_REQUIRED)
Write-Host "Sleep is blocked while these steps run." -ForegroundColor Yellow
$started = Get-Date
try {
    & $py -u training\v3\download.py
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Download did not finish. Run the same command again to resume." -ForegroundColor Red
        return
    }
    & $py -u training\v3\measure.py --procs $Procs
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Measurement did not finish. Run the same command again to resume." -ForegroundColor Red
        return
    }
    Write-Host ("Both steps finished in {0:N1} h." -f ((Get-Date) - $started).TotalHours) -ForegroundColor Green
}
finally {
    [void][MelanoTrack.Power]::SetThreadExecutionState($ES_CONTINUOUS)
    Write-Host "Sleep is allowed again. This window stays open; you can close it now." -ForegroundColor Yellow
}
