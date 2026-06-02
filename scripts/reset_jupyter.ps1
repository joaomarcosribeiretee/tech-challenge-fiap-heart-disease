# Reseta kernels Jupyter presos (rode com o Cursor FECHADO)
$ErrorActionPreference = "SilentlyContinue"

Write-Host "1. Encerrando processos python/jupyter..."
Get-Process python, jupyter -ErrorAction SilentlyContinue | Stop-Process -Force
Start-Sleep -Seconds 2

Write-Host "2. Limpando arquivos de conexao antigos..."
Remove-Item "$env:APPDATA\jupyter\runtime\*" -Force -Recurse
Remove-Item "$env:LOCALAPPDATA\Temp\ipykernel_*" -Force -Recurse
Remove-Item "$env:LOCALAPPDATA\Temp\kernel-*.json" -Force

$root = Split-Path -Parent $PSScriptRoot
$py = Join-Path $root ".venv\Scripts\python.exe"

if (-not (Test-Path $py)) {
    Write-Host "ERRO: .venv nao encontrado em $root"
    exit 1
}

Write-Host "3. Reinstalando ipykernel no .venv..."
& $py -m pip install --force-reinstall ipykernel
& $py -m ipykernel install --prefix="$root\.venv" --name=python3 --display-name="Python 3.14 (.venv)"

Write-Host "4. Testando kernel..."
& $py -c "import ipykernel; print('ipykernel OK:', ipykernel.__version__)"

Write-Host ""
Write-Host "PRONTO. Agora:"
Write-Host "  - Abra o Cursor de novo"
Write-Host "  - Abra notebooks/00_teste_kernel.ipynb"
Write-Host "  - Kernel: 'Python 3.14 (.venv)' ou Python Environments -> .venv\Scripts\python.exe"
Write-Host "  - NAO use 'FIAP' se ainda der erro"
