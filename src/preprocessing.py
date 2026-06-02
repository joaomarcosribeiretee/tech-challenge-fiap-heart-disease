# -*- coding: utf-8 -*-
"""Funções reutilizáveis de pré-processamento — Tech Challenge FIAP."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42

NUMERIC_FEATURES = ["age", "trestbps", "chol", "thalach", "oldpeak"]
CATEGORICAL_FEATURES = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]
TARGET_COLUMN = "target"

# Domínios clínicos esperados (códigos válidos após merge UCI)
DOMAIN_RULES: dict[str, set[int | float]] = {
    "sex": {0, 1},
    "cp": {0, 1, 2, 3},
    "fbs": {0, 1},
    "restecg": {0, 1, 2},
    "exang": {0, 1},
    "slope": {0, 1, 2},
    "ca": {0, 1, 2, 3},
    "thal": {1, 2, 3},
    "target": {0, 1},
}

# Limites plausíveis para variáveis contínuas (valores fora viram NaN)
PHYSICAL_BOUNDS: dict[str, tuple[float, float]] = {
    "age": (1, 120),
    "trestbps": (1, 300),
    "chol": (1, 600),
    "thalach": (40, 250),
    "oldpeak": (0, 10),
}


def load_data(path: str | Path) -> pd.DataFrame:
    """Carrega o CSV bruto e padroniza o nome da coluna de frequência cardíaca."""
    df = pd.read_csv(path)
    if "thalachh" in df.columns and "thalach" not in df.columns:
        df = df.rename(columns={"thalachh": "thalach"})
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Limpeza conservadora baseada na EDA:
    - '?' -> NaN
    - conversão numérica
    - remoção de duplicatas
    - códigos fora do domínio -> NaN
    - valores fisicamente implausíveis -> NaN
    """
    out = df.copy()
    out = out.replace("?", np.nan)

    numeric_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET_COLUMN]
    for col in numeric_cols:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    n_before_dup = len(out)
    out = out.drop_duplicates().reset_index(drop=True)
    out.attrs["duplicates_removed"] = n_before_dup - len(out)

    for col, valid in DOMAIN_RULES.items():
        if col not in out.columns:
            continue
        mask_invalid = out[col].notna() & ~out[col].isin(valid)
        out.loc[mask_invalid, col] = np.nan

    for col, (low, high) in PHYSICAL_BOUNDS.items():
        if col not in out.columns:
            continue
        mask_oob = out[col].notna() & ((out[col] < low) | (out[col] > high))
        out.loc[mask_oob, col] = np.nan

    if TARGET_COLUMN in out.columns:
        out = out.dropna(subset=[TARGET_COLUMN])
        out[TARGET_COLUMN] = out[TARGET_COLUMN].astype(int)

    return out


def split_data(
    df: pd.DataFrame,
    target_column: str = TARGET_COLUMN,
    test_size: float = 0.15,
    val_size: float = 0.15,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """
    Divide em treino (70%), validação (15%) e teste (15%) com estratificação.

    A validação é extraída do bloco de treino inicial (85%) para comparar modelos
    e hiperparâmetros; o teste permanece intocado até a avaliação final.
    """
    if target_column not in df.columns:
        raise ValueError(f"Coluna alvo '{target_column}' não encontrada.")

    X = df.drop(columns=[target_column])
    y = df[target_column]

    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    relative_val_size = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval,
        y_trainval,
        test_size=relative_val_size,
        stratify=y_trainval,
        random_state=random_state,
    )

    return {
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
    }


def build_preprocessor(
    numeric_features: list[str] | None = None,
    categorical_features: list[str] | None = None,
) -> ColumnTransformer:
    """
    Pipeline sklearn: imputação + escala (numéricas) e imputação + OneHot (categóricas).

    OneHot evita que o modelo interprete ordem artificial em códigos como cp=3 > cp=0.
    """
    numeric_features = numeric_features or NUMERIC_FEATURES
    categorical_features = categorical_features or CATEGORICAL_FEATURES

    numeric_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
    )


def save_processed_data(df: pd.DataFrame, path: str | Path) -> Path:
    """Salva dataset limpo (sem escala/encoding) para rastreabilidade."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def correlation_with_target(
    df: pd.DataFrame,
    target_column: str = TARGET_COLUMN,
) -> pd.Series:
    """Correlação de Pearson das variáveis numéricas com o target."""
    numeric_df = df.copy()
    cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES + [target_column]
    for col in cols:
        if col in numeric_df.columns:
            numeric_df[col] = pd.to_numeric(numeric_df[col], errors="coerce")
    return (
        numeric_df[cols]
        .corr(numeric_only=True)[target_column]
        .drop(target_column)
        .sort_values(key=lambda s: s.abs(), ascending=False)
    )
