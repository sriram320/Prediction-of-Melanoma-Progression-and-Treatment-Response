# Downloads the trained models v2, v3, the 3D body scan model and the quick check model from GitHub Releases into ml_service\models (ignored by git). Uploads nothing.
#   $env:MODEL_RELEASE_URL = "https://github.com/<owner>/<repo>/releases/download/<tag>"
#   powershell -ExecutionPolicy Bypass -File scripts\dev\download_models.ps1
# The URL may also stand in .env. A file is put in place only if its SHA-256 matches
# model_checksums_v2.txt, _v3.txt, _3d.txt or _quick.txt. -Destination is the v2 folder; the others go into their own folders beside it.
# An installed file with another checksum is never overwritten without -Force.
param([string]$Url, [string]$Destination, [switch]$Force)
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"   # the progress bar makes Windows PowerShell downloads many times slower
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
$root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
if (-not $Url) { $Url = $env:MODEL_RELEASE_URL }
if (-not $Url -and (Test-Path (Join-Path $root ".env"))) {
    foreach ($line in Get-Content (Join-Path $root ".env")) {
        if ($line -match '^\s*MODEL_RELEASE_URL\s*=\s*(.*?)\s*$') { $Url = $Matches[1].Trim('"') }
    }
}
if (-not $Destination) { $Destination = Join-Path $root "ml_service\models\melanotrack-longitudinal\v2" }
function Get-Sha256($path) { (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLower() }

$todo = @()
$folders = @{ v2 = $Destination; v3 = (Join-Path (Split-Path -Parent $Destination) "v3")
    "3d" = (Join-Path (Split-Path -Parent (Split-Path -Parent $Destination)) "melanotrack-3d-tbp\v1")
    quick = (Join-Path (Split-Path -Parent (Split-Path -Parent $Destination)) "melanotrack-quickcheck\v1") }
foreach ($version in "v2", "v3", "3d", "quick") { foreach ($line in Get-Content (Join-Path $PSScriptRoot "model_checksums_$version.txt")) {
    if ($line -notmatch '^([0-9a-f]{64})\s+(\d+)\s+([A-Za-z0-9_.]+)(?:\s+([A-Za-z0-9_.-]+))?$') { continue }
    $f = [pscustomobject]@{ Sha = $Matches[1]; Bytes = [long]$Matches[2]; Name = $Matches[3]; Release = $Matches[4]; Path = (Join-Path $folders[$version] $Matches[3]) }
    if (Test-Path -LiteralPath $f.Path) {
        if ((Get-Sha256 $f.Path) -eq $f.Sha) { Write-Host "ok        $version  $($f.Name)"; continue }
        if (-not $Force) { throw "$($f.Path) has another checksum. Nothing was changed. Use -Force to replace it." }
    }
    $todo += $f
} }
if (-not $todo) { Write-Host "All model files are installed in $($folders.v2), $($folders.v3), $($folders."3d") and $($folders.quick)"; exit 0 }
if (-not $Url) { throw "Set MODEL_RELEASE_URL to the address of the release files, https://github.com/<owner>/<repo>/releases/download/<tag>" }
if ($Url -notmatch '^https://') { throw "MODEL_RELEASE_URL must start with https://" }

New-Item -ItemType Directory -Force $folders.v2, $folders.v3, $folders."3d", $folders.quick | Out-Null
foreach ($f in $todo) {
    $part = "$($f.Path).part"
    $from = $Url.TrimEnd('/')
    if ($f.Release) { $from = $from -replace '/[^/]+$', "/$($f.Release)" }   # the same repository, another release
    Write-Host ("download  {0} ({1:N2} MB)" -f $f.Name, ($f.Bytes / 1e6))
    try {
        Invoke-WebRequest -Uri "$from/$($f.Name)" -OutFile $part -UseBasicParsing
        $got = Get-Sha256 $part
        if ($got -ne $f.Sha) { throw "Checksum of $($f.Name) is wrong: expected $($f.Sha), got $got. The file was not installed." }
        Move-Item -LiteralPath $part -Destination $f.Path -Force
    }
    finally { if (Test-Path -LiteralPath $part) { Remove-Item -LiteralPath $part -Force } }
}
Write-Host "Installed in $($folders.v2), $($folders.v3), $($folders."3d") and $($folders.quick). Restart the ml-service and the backend to use the trained model."
