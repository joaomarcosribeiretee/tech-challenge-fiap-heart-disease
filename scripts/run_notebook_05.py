# -*- coding: utf-8 -*-
"""Executa o notebook 05 pelo terminal se o Cursor travar no kernel."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "05_evaluation_explainability.ipynb"
OUT = ROOT / "notebooks" / "05_evaluation_explainability_executed.ipynb"
PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"


def main() -> int:
    if not PYTHON.is_file():
        print("Crie o .venv na raiz do projeto antes de rodar este script.")
        return 1
    if not NB.is_file():
        print(f"Notebook não encontrado: {NB}")
        return 1
    cmd = [
        str(PYTHON),
        "-m",
        "jupyter",
        "nbconvert",
        "--to",
        "notebook",
        "--execute",
        str(NB),
        "--output",
        OUT.name,
        "--output-dir",
        str(NB.parent),
        "--ExecutePreprocessor.timeout=600",
    ]
    print("Executando:", " ".join(cmd))
    return subprocess.call(cmd, cwd=str(ROOT))


if __name__ == "__main__":
    raise SystemExit(main())
