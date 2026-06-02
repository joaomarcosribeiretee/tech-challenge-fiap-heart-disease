# Executa notebooks pelo terminal (sem depender do kernel do Cursor)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$py = Join-Path $root ".venv\Scripts\python.exe"

$notebooks = @(
    "01_eda.ipynb",
    "02_preprocessing.ipynb",
    "03_modeling.ipynb",
    "04_rf_tuning.ipynb",
    "05_evaluation_explainability.ipynb"
)

foreach ($nb in $notebooks) {
    $path = Join-Path $root "notebooks" $nb
    if (-not (Test-Path $path)) { Write-Warning "Pulando: $nb"; continue }
    Write-Host "`n=== Executando $nb (pode demorar) ===" -ForegroundColor Cyan
    & $py -m jupyter nbconvert --to notebook --execute $path `
        --output-dir (Join-Path $root "notebooks") `
        --output ($nb -replace '\.ipynb$', '_executed.ipynb') `
        --ExecutePreprocessor.timeout=1200
}
Write-Host "`nConcluido." -ForegroundColor Green
