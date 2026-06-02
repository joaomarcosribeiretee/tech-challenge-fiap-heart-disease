# -*- coding: utf-8 -*-
"""Treinamento de modelos de classificação — Tech Challenge FIAP."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.evaluate import evaluate_pipeline, metrics_dict_to_row, save_metrics_table
from src.preprocessing import (
    RANDOM_STATE,
    build_preprocessor,
    clean_data,
    load_data,
    split_data,
)

# Defina manualmente após comparar métricas na validação (ver notebook 03_modeling)
CHOSEN_MODEL_NAME: str | None = None


def build_model_pipelines() -> dict[str, Pipeline]:
    """Retorna os classificadores com o mesmo pré-processador."""
    preprocessor = build_preprocessor()

    models: dict[str, Any] = {
        "logistic_regression": LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=100,
            random_state=RANDOM_STATE,
            n_jobs=1,  # n_jobs=1 garante determinismo com random_state fixo
        ),
        "knn": KNeighborsClassifier(n_neighbors=7),
        "xgboost": XGBClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            eval_metric="logloss",
        ),
    }

    return {
        name: Pipeline([("preprocessor", preprocessor), ("classifier", clf)])
        for name, clf in models.items()
    }


def train_models(
    pipelines: dict[str, Pipeline],
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> dict[str, Pipeline]:
    """Ajusta cada pipeline somente no conjunto de treino."""
    fitted: dict[str, Pipeline] = {}
    for name, pipe in pipelines.items():
        pipe.fit(X_train, y_train)
        fitted[name] = pipe
    return fitted


def evaluate_all_on_split(
    fitted_pipelines: dict[str, Pipeline],
    X: pd.DataFrame,
    y: pd.Series,
    split_name: str,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """Avalia todos os modelos em um conjunto e retorna tabela + detalhes."""
    rows: list[dict[str, Any]] = []
    details: dict[str, dict[str, Any]] = {}

    for name, pipe in fitted_pipelines.items():
        result = evaluate_pipeline(pipe, X, y)
        rows.append(metrics_dict_to_row(name, result["metrics"], split_name))
        details[name] = result

    return pd.DataFrame(rows), details


def rank_models_on_validation(
    val_metrics: pd.DataFrame,
    metric: str = "recall",
) -> pd.DataFrame:
    """Ordena modelos na validação por uma métrica (apenas referência; escolha é manual)."""
    subset = val_metrics[val_metrics["split"] == "validation"].copy()
    if subset.empty:
        raise ValueError("Nenhuma métrica de validação encontrada.")
    return subset.sort_values(metric, ascending=False).reset_index(drop=True)


def resolve_chosen_model(
    val_metrics: pd.DataFrame,
    chosen_name: str | None = None,
    fitted_names: list[str] | None = None,
) -> str:
    """Valida o nome do modelo escolhido manualmente."""
    chosen = chosen_name or CHOSEN_MODEL_NAME
    if not chosen:
        raise ValueError(
            "Defina o modelo escolhido: CHOSEN_MODEL_NAME em src/train.py "
            "ou parâmetro chosen_model_name em run_training_workflow()."
        )
    available = fitted_names or val_metrics["model"].unique().tolist()
    if chosen not in available:
        raise ValueError(f"Modelo '{chosen}' inválido. Opções: {available}")
    return chosen


def save_model(pipeline: Pipeline, path: str | Path) -> Path:
    """Persiste o pipeline completo (pré-processamento + classificador)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path)
    return path


def load_model(path: str | Path) -> Pipeline:
    """Carrega pipeline salvo."""
    return joblib.load(path)


def run_training_workflow(
    data_path: str | Path,
    model_dir: str | Path = "models",
    metrics_dir: str | Path = "reports/metrics",
    chosen_model_name: str | None = None,
) -> dict[str, Any]:
    """
    Fluxo completo: carga, split 70/15/15, treino, validação, teste, save.

    Returns
    -------
    dict com pipelines, métricas, nome do melhor modelo e caminhos salvos.
    """
    df = clean_data(load_data(data_path))
    splits = split_data(df)

    pipelines = build_model_pipelines()
    fitted = train_models(
        pipelines,
        splits["X_train"],
        splits["y_train"],
    )

    val_table, val_details = evaluate_all_on_split(
        fitted, splits["X_val"], splits["y_val"], "validation"
    )
    chosen_name = resolve_chosen_model(
        val_table,
        chosen_name=chosen_model_name,
        fitted_names=list(fitted.keys()),
    )

    test_table, test_details = evaluate_all_on_split(
        {chosen_name: fitted[chosen_name]},
        splits["X_test"],
        splits["y_test"],
        "test",
    )

    all_metrics = pd.concat([val_table, test_table], ignore_index=True)
    metrics_path = Path(metrics_dir) / "model_comparison.csv"
    save_metrics_table(all_metrics, metrics_path)

    model_path = save_model(fitted[chosen_name], Path(model_dir) / "best_model.joblib")

    return {
        "fitted_pipelines": fitted,
        "splits": splits,
        "val_metrics": val_table,
        "test_metrics": test_table,
        "all_metrics": all_metrics,
        "val_details": val_details,
        "test_details": test_details,
        "chosen_model_name": chosen_name,
        "model_path": model_path,
        "metrics_path": metrics_path,
    }
