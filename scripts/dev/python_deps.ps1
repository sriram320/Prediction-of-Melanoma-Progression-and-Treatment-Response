# Used by start_backend.ps1 and start_ml_service.ps1. Both services run from backend\.venv, so it needs the packages of
# both requirements files. Installs them only when something is missing.
param([Parameter(Mandatory)][string]$Python)
$root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
& $Python -c "import importlib.util as u, sys; sys.exit(any(u.find_spec(m) is None for m in ('fastapi', 'sqlalchemy', 'onnxruntime', 'cv2', 'scipy')))"
if ($LASTEXITCODE -ne 0) {
    Write-Host "Installing the Python packages of the backend and the ml-service..."
    & $Python -m pip install -q -r (Join-Path $root "backend\requirements.txt") -r (Join-Path $root "ml_service\requirements.txt")
    if ($LASTEXITCODE -ne 0) { throw "Installing the Python packages failed" }
}
