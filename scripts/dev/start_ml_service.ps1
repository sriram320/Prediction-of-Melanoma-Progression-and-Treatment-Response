# Start the ml-service locally on :8100 (reuses the backend virtualenv; its deps are a subset).
#   powershell -ExecutionPolicy Bypass -File scripts\dev\start_ml_service.ps1                 (mock model)
#   powershell -ExecutionPolicy Bypass -File scripts\dev\start_ml_service.ps1 -Model trained   (trained research model)
# The same model must be active in the database: see backend\app\scripts\register_model.py.
param([ValidateSet("mock", "trained")][string]$Model, [string]$Version = "0.1.0")
$ErrorActionPreference = "Stop"
$root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$py = Join-Path $root "backend\.venv\Scripts\python.exe"
if (-not (Test-Path $py)) { throw "Run scripts\dev\start_backend.ps1 once first (it creates the virtualenv)." }
if ($Model -eq "trained") {
    $env:MODEL_ADAPTER = "longitudinal"
    $env:MODEL_DIR = Join-Path $root "ml_service\models\melanotrack-longitudinal\$Version"
    if (-not (Test-Path (Join-Path $env:MODEL_DIR "sequence.onnx"))) { throw "Trained model files not found in $env:MODEL_DIR" }
} elseif ($Model -eq "mock") {
    $env:MODEL_ADAPTER = "mock"
    $env:MODEL_DIR = "/models/mock/0.1.0"
}
if (-not $env:MODEL_ADAPTER) { $env:MODEL_ADAPTER = "mock" }
& $py -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8100 --app-dir (Join-Path $root "ml_service")
