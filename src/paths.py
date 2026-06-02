# -*- coding: utf-8 -*-
"""Caminhos do projeto — funciona com Jupyter na raiz ou em notebooks/."""

from __future__ import annotations

from pathlib import Path

RAW_DATA_REL = Path("data/raw/raw_merged_heart_dataset.csv")
CLEAN_DATA_REL = Path("data/processed/heart_cleaned.csv")


def resolve_project_root() -> Path:
    """
    Localiza a raiz do repositório subindo a partir do diretório de trabalho.

    Necessário porque o Cursor/Jupyter costuma usar a raiz do workspace como cwd,
    e ``Path("..")`` apontaria para fora do projeto.
    """
    for candidate in (Path.cwd(), *Path.cwd().parents):
        if (candidate / RAW_DATA_REL).is_file():
            return candidate
        if (candidate / "src" / "preprocessing.py").is_file():
            return candidate
    raise FileNotFoundError(
        "Raiz do projeto não encontrada. Abra o workspace "
        "tech-challenge-fiap-heart-disease e confira se existe "
        f"{RAW_DATA_REL.as_posix()}."
    )


def raw_data_path(root: Path | None = None) -> Path:
    root = root or resolve_project_root()
    path = root / RAW_DATA_REL
    if not path.is_file():
        raise FileNotFoundError(f"Dataset não encontrado: {path}")
    return path
