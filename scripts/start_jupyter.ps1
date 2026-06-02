# Abre Jupyter no navegador (funciona quando o Cursor trava o kernel)
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
& "$root\.venv\Scripts\Activate.ps1"
Write-Host "Abrindo Jupyter em http://localhost:8888"
Write-Host "No notebook, kernel: Python 3.14 (.venv)"
jupyter notebook
