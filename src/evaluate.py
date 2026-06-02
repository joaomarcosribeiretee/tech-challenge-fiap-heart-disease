# -*- coding: utf-8 -*-
"""Métricas de classificação — Tech Challenge FIAP."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import ClassifierMixin
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline

METRIC_NAMES = ("accuracy", "precision", "recall", "f1", "roc_auc")


def compute_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    y_proba: np.ndarray | None = None,
) -> dict[str, float]:
    """Calcula métricas obrigatórias do Tech Challenge."""
    metrics: dict[str, float] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    if y_proba is not None:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_proba))
    return metrics


def evaluate_pipeline(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
) -> dict[str, Any]:
    """Prediz e retorna métricas + matriz de confusão."""
    y_pred = pipeline.predict(X)
    y_proba = None
    if hasattr(pipeline, "predict_proba"):
        y_proba = pipeline.predict_proba(X)[:, 1]

    return {
        "metrics": compute_metrics(y, y_pred, y_proba),
        "y_pred": y_pred,
        "y_proba": y_proba,
        "confusion_matrix": confusion_matrix(y, y_pred),
        "classification_report": classification_report(y, y_pred, zero_division=0),
    }


def metrics_dict_to_row(model_name: str, metrics: dict[str, float], split: str) -> dict[str, Any]:
    """Formata métricas para tabela comparativa."""
    return {"model": model_name, "split": split, **metrics}


def compare_models(
    results: list[dict[str, Any]],
) -> pd.DataFrame:
    """Consolida resultados de vários modelos em DataFrame."""
    return pd.DataFrame(results).sort_values("recall", ascending=False)


def plot_confusion_matrix(
    cm: np.ndarray,
    title: str,
    labels: tuple[str, str] = ("Sem doença (0)", "Com doença (1)"),
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Plota matriz de confusão."""
    import seaborn as sns

    if ax is None:
        _, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
    )
    ax.set_xlabel("Predito")
    ax.set_ylabel("Real")
    ax.set_title(title)
    return ax


def plot_roc_curve(
    y_true: np.ndarray | pd.Series,
    y_proba: np.ndarray,
    title: str,
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Plota curva ROC."""
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5))
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    auc = roc_auc_score(y_true, y_proba)
    ax.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8)
    ax.set_xlabel("Taxa de falso positivo")
    ax.set_ylabel("Taxa de verdadeiro positivo (Recall)")
    ax.set_title(title)
    ax.legend(loc="lower right")
    return ax


def save_metrics_table(df: pd.DataFrame, path: str | Path) -> Path:
    """Salva tabela de métricas em CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path
