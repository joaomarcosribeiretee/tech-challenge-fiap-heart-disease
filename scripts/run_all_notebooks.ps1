# Executa todos os notebooks na ordem do pipeline (sem depender do kernel do IDE)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$py = Join-Path $root ".venv\Scripts\python.exe"

$notebooks = @(
    "01_data_exploration.ipynb",
    "02_data_preprocessing.ipynb",
    "03_modeling.ipynb",
    "04a_model_training_tuning.ipynb",
    "04b_model_evaluation_explainability.ipynb"
)

foreach ($nb in $notebooks) {
    $path = Join-Path $root "notebooks" $nb
    if (-not (Test-Path $path)) { Write-Warning "Pulando: $nb"; continue }
    Write-Host "`n=== Executando $nb (pode demorar) ===" -ForegroundColor Cyan
    & $py -m jupyter nbconvert --to notebook --execute $path `
        --inplace `
        --ExecutePreprocessor.timeout=1800
}
Write-Host "`nConcluido." -ForegroundColor Green
