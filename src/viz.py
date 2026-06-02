# -*- coding: utf-8 -*-
"""Visualizações para relatórios e apresentação — Tech Challenge FIAP."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

METRIC_LABELS = {
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1 Score",
    "roc_auc": "ROC-AUC",
}

MODEL_LABELS = {
    "logistic_regression": "Regressão Logística",
    "random_forest": "Random Forest",
    "knn": "KNN",
    "xgboost": "XGBoost",
    "rf_baseline": "RF Baseline",
    "rf_tuned": "RF Otimizado",
}


def _display_name(model: str) -> str:
    return MODEL_LABELS.get(model, model.replace("_", " ").title())


def plot_models_metrics_comparison(
    metrics_df: pd.DataFrame,
    metrics: tuple[str, ...] = ("recall", "f1", "roc_auc", "precision"),
    split: str = "validation",
    title: str = "Comparação de modelos — validação",
    figsize: tuple[float, float] = (10, 5),
) -> plt.Figure:
    """Barras agrupadas por métrica para vários classificadores."""
    sub = metrics_df[metrics_df["split"] == split].copy()
    sub["model_label"] = sub["model"].map(_display_name)

    long_df = sub.melt(
        id_vars=["model_label"],
        value_vars=list(metrics),
        var_name="metric",
        value_name="score",
    )
    long_df["metric"] = long_df["metric"].map(METRIC_LABELS)

    fig, ax = plt.subplots(figsize=figsize)
    sns.barplot(
        data=long_df,
        x="metric",
        y="score",
        hue="model_label",
        ax=ax,
        palette="Set2",
    )
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("")
    ax.set_ylabel("Score")
    ax.set_title(title)
    ax.legend(title="Modelo", bbox_to_anchor=(1.02, 1), loc="upper left")
    ax.axhline(0.5, color="gray", linewidth=0.6, linestyle="--", alpha=0.5)
    fig.tight_layout()
    return fig


def plot_baseline_vs_optimized(
    comparison_df: pd.DataFrame,
    metrics: tuple[str, ...] = ("recall", "precision", "f1", "roc_auc", "accuracy"),
    title: str = "Random Forest — Baseline vs Otimizado",
    figsize: tuple[float, float] = (11, 5),
) -> plt.Figure:
    """
    Espera colunas: model, split, accuracy, precision, recall, f1, roc_auc
    com linhas rf_baseline / rf_tuned em validation e test.
    """
    split_pt = {"validation": "validação", "test": "teste", "train": "treino"}
    df = comparison_df[comparison_df["split"].isin(["validation", "test"])].copy()
    df["cenário"] = df.apply(
        lambda r: (
            f"{'Baseline' if 'baseline' in str(r['model']).lower() else 'Otimizado'}"
            f" ({split_pt.get(r['split'], r['split'])})"
        ),
        axis=1,
    )

    long_df = df.melt(
        id_vars=["cenário"],
        value_vars=list(metrics),
        var_name="metric",
        value_name="score",
    )
    long_df["metric"] = long_df["metric"].map(METRIC_LABELS)

    fig, ax = plt.subplots(figsize=figsize)
    sns.barplot(data=long_df, x="metric", y="score", hue="cenário", ax=ax, palette="Set1")
    ax.set_ylim(0, 1.05)
    ax.set_title(title)
    ax.set_ylabel("Score")
    ax.legend(title="", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    fig.tight_layout()
    return fig


def plot_metrics_heatmap(
    metrics_df: pd.DataFrame,
    split: str = "validation",
    title: str = "Heatmap de métricas",
    figsize: tuple[float, float] = (8, 4),
) -> plt.Figure:
    """Heatmap modelo × métrica."""
    sub = metrics_df[metrics_df["split"] == split].copy()
    sub.index = sub["model"].map(_display_name)
    cols = [c for c in METRIC_LABELS if c in sub.columns]
    data = sub[cols]

    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(data, annot=True, fmt=".2f", cmap="YlGnBu", vmin=0, vmax=1, ax=ax)
    ax.set_title(title)
    ax.set_ylabel("")
    fig.tight_layout()
    return fig
