# Used by start_backend.ps1 and start_ml_service.ps1, so both run the same model.
# Order: the script's own arguments, then the environment, then .env, then the default (trained, v2).
param([string]$Model, [string]$Version)
$root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$envFile = Join-Path $root ".env"
$file = @{}
if (Test-Path $envFile) {
    foreach ($line in Get-Content $envFile) {
        if ($line -match '^\s*(MODEL_ADAPTER|MODEL_VERSION)\s*=\s*(.*?)\s*$') { $file[$Matches[1]] = $Matches[2].Trim('"') }
    }
}
function Select-First { foreach ($v in $args) { if ($v) { return $v } } }
$env:MODEL_ADAPTER = Select-First $Model $env:MODEL_ADAPTER $file["MODEL_ADAPTER"] "trained"
$env:MODEL_VERSION = Select-First $Version $env:MODEL_VERSION $file["MODEL_VERSION"] "v2"
$env:MODELS_ROOT = Join-Path $root "ml_service\models"
$env:MODEL_DIR = ""
