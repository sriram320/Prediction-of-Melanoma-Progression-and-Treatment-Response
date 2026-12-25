# Opens the website to a phone on the same Wi-Fi or hotspot, for as long as this window is open.
#   powershell -ExecutionPolicy Bypass -File scripts\dev\phone_access.ps1
# Start the backend and the ml-service first. SWITCH OFF: press Ctrl+C or close this window. Nothing else is opened: the backend, the
# ml-service and the database still listen on this computer only.
# It serves the finished build, not the development server, on one network address of this computer.
# The connection is plain http, so use it on your own hotspot only, never on public Wi-Fi.
param([string]$Address, [int]$Port = 5174, [switch]$SkipBuild)
$ErrorActionPreference = "Stop"
$frontend = (Resolve-Path (Join-Path $PSScriptRoot "..\..\frontend")).Path
if (-not $Address) {
    # the address of the Wi-Fi in use, or of this computer's own mobile hotspot (192.168.137.1)
    $found = @(Get-NetIPAddress -AddressFamily IPv4 | Where-Object {
        $_.IPAddress -match '^(10\.|192\.168\.|172\.(1[6-9]|2\d|3[01])\.)' -and $_.AddressState -eq "Preferred" -and
        ($_.IPAddress -eq "192.168.137.1" -or (Get-NetIPConfiguration -InterfaceIndex $_.InterfaceIndex -ErrorAction SilentlyContinue).IPv4DefaultGateway) })
    $hotspot = $found | Where-Object { $_.IPAddress -eq "192.168.137.1" }
    $Address = if ($hotspot) { $hotspot.IPAddress } elseif ($found) { $found[0].IPAddress } else { "" }
    if (-not $Address) { throw "This computer has no Wi-Fi or hotspot address. Connect it to your phone's hotspot first." }
    if ($found.Count -gt 1) { Write-Host "Addresses found: $($found.IPAddress -join ', '). Another one: -Address <address>" }
}
try { $null = Invoke-WebRequest "http://127.0.0.1:8000/api/v1/health" -UseBasicParsing -TimeoutSec 5 } catch { Write-Warning "The backend does not answer on this computer. Start it first (scripts\dev\start_backend.ps1)." }
$env:PHONE_ADDRESS = $Address
Push-Location $frontend
try {
    if (-not $SkipBuild) { & npm.cmd run build; if ($LASTEXITCODE -ne 0) { throw "The build failed" } }
    $Host.UI.RawUI.WindowTitle = "MelanoTrack phone access is ON (close this window to switch it off)"
    Write-Host ""
    Write-Host "On the phone, connected to the same hotspot, open:   http://${Address}:$Port" -ForegroundColor Green
    Write-Host "Switch off: Ctrl+C or close this window." -ForegroundColor Yellow
    Write-Host ""
    & npm.cmd exec -- vite preview --host $Address --port $Port --strictPort
}
finally { Pop-Location; Write-Host "Phone access is off." }
