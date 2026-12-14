# Start the FastAPI backend locally (hot reload) against the local PostgreSQL from .env.
# Applies migrations and the idempotent seed first, then makes the model in .env active (default: trained v2).
#   powershell -ExecutionPolicy Bypass -File scripts\dev\start_backend.ps1 [-Model mock|trained] [-Version v2|v0.1.0]
param([ValidateSet("mock", "trained")][string]$Model, [ValidateSet("v2", "v0.1.0")][string]$Version)
$ErrorActionPreference = "Stop"
$backend = Resolve-Path (Join-Path $PSScriptRoot "..\..\backend")
$py = Join-Path $backend ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) {
    Write-Host "Creating backend virtualenv..."
    py -3.11 -m venv (Join-Path $backend ".venv")
    & $py -m pip install -q --upgrade pip
    & $py -m pip install -q -r (Join-Path $backend "requirements.txt")
}
. (Join-Path $PSScriptRoot "model_env.ps1") -Model $Model -Version $Version
Push-Location $backend
try {
    & $py -m alembic upgrade head
    if ($LASTEXITCODE -ne 0) { throw "Migration failed - is PostgreSQL running and has setup_local_db.ps1 been run?" }
    & $py -m app.scripts.seed
    if ($LASTEXITCODE -ne 0) { throw "Seed failed" }
    & $py -m app.scripts.register_model sync
    if ($LASTEXITCODE -ne 0) { throw "The model could not be made active" }
    & $py -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
}
finally {
    Pop-Location
}
