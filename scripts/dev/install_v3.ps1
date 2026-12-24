# Installs the frozen model v3 into ml_service\models\melanotrack-longitudinal\v3 (ignored by git) from local files:
# the five stage-1 members and stage2.json written by training\v3\train.py, and training\v3\frozen.json.
#   powershell -ExecutionPolicy Bypass -File scripts\dev\install_v3.ps1 [-Source training\data\v3\model]
# Every file is checked against model_checksums_v3.txt first; nothing is installed unless all match. download_models.ps1 gets the same
# files from the release model-v3; this script is for the computer that trained the model.
param([string]$Source)
$ErrorActionPreference = "Stop"
$root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
if (-not $Source) { $Source = Join-Path $root "training\data\v3\model" }
$dest = Join-Path $root "ml_service\models\melanotrack-longitudinal\v3"
$files = @()
foreach ($line in Get-Content (Join-Path $PSScriptRoot "model_checksums_v3.txt")) {
    if ($line -notmatch '^([0-9a-f]{64})\s+(\d+)\s+([A-Za-z0-9_.]+)(?:\s+\S+)?$') { continue }
    $sha, $name = $Matches[1], $Matches[3]
    if ($name -eq "frozen.json") {   # git may have changed the line ends; the frozen file has plain ones
        $bytes = [Text.Encoding]::UTF8.GetBytes([IO.File]::ReadAllText((Join-Path $root "training\v3\frozen.json")).Replace("`r`n", "`n"))
    } else { $bytes = [IO.File]::ReadAllBytes((Join-Path $Source $name)) }
    $got = -join ([Security.Cryptography.SHA256]::Create().ComputeHash($bytes) | ForEach-Object { $_.ToString("x2") })
    if ($got -ne $sha) { throw "$name has another checksum. Nothing was installed." }
    $files += [pscustomobject]@{ Name = $name; Bytes = $bytes }
}
New-Item -ItemType Directory -Force $dest | Out-Null
foreach ($f in $files) { [IO.File]::WriteAllBytes((Join-Path $dest $f.Name), $f.Bytes) }
Write-Host "Installed $($files.Count) files in $dest. Set MODEL_VERSION=v3 and restart both services."
