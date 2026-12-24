# Start the ml-service locally on :8100 (reuses the backend virtualenv; its deps are a subset).
#   powershell -ExecutionPolicy Bypass -File scripts\dev\start_ml_service.ps1                                  (the model in .env; default trained v2)
#   powershell -ExecutionPolicy Bypass -File scripts\dev\start_ml_service.ps1 -Model trained -Version v0.1.0   (the first trained model)
#   powershell -ExecutionPolicy Bypass -File scripts\dev\start_ml_service.ps1 -Model mock
# The same model must be active in the database. start_backend.ps1 takes the same arguments and takes care of that.
param([ValidateSet("mock", "trained")][string]$Model, [ValidateSet("v2", "v3", "v0.1.0")][string]$Version)
$ErrorActionPreference = "Stop"
$root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$py = Join-Path $root "backend\.venv\Scripts\python.exe"
if (-not (Test-Path $py)) { throw "Run scripts\dev\start_backend.ps1 once first (it creates the virtualenv)." }
& (Join-Path $PSScriptRoot "python_deps.ps1") -Python $py
. (Join-Path $PSScriptRoot "model_env.ps1") -Model $Model -Version $Version
if ($env:MODEL_ADAPTER -ne "mock") {
    $folder = Join-Path $env:MODELS_ROOT ("melanotrack-longitudinal\" + ($env:MODEL_VERSION -replace '^v0', '0'))
    if (-not (Test-Path (Join-Path $folder $(if ($env:MODEL_VERSION -eq "v3") { "frozen.json" } else { "sequence.onnx" })))) { Write-Warning "Trained weights not found in $folder. Every analysis will be referred without a result. See scripts\dev\download_models.ps1$(if ($env:MODEL_VERSION -eq "v3") { " and install_v3.ps1" })." }
}
Write-Host "Model: $env:MODEL_ADAPTER $(if ($env:MODEL_ADAPTER -ne 'mock') { $env:MODEL_VERSION })"
& $py -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8100 --app-dir (Join-Path $root "ml_service")
