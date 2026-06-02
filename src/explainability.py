# -*- coding: utf-8 -*-
"""Explicabilidade — Feature Importance e SHAP."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline

from src.preprocessing import CATEGORICAL_FEATURES
from src.tuning import CHOSEN_THRESHOLD, get_feature_importance, get_proba_positive


def get_transformed_matrix(
    pipeline: Pipeline,
    X: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """Retorna features transformadas e nomes após o pré-processador."""
    pre = pipeline.named_steps["preprocessor"]
    X_t = pre.transform(X)
    names = pre.get_feature_names_out()
    return X_t, names


def aggregate_feature_importance(pipeline: Pipeline) -> pd.DataFrame:
    """Agrega importâncias OHE de volta à feature clínica original.

    Após OneHotEncoding, 'cp' vira cat__cp_0, cat__cp_1, cat__cp_2, cat__cp_3.
    Esta função soma as importâncias de todas as colunas que vieram da mesma
    feature original, devolvendo uma visão clínica direta (1 linha por variável).
    """
    pre = pipeline.named_steps["preprocessor"]
    clf = pipeline.named_steps["classifier"]
    names = pre.get_feature_names_out()
    imp = clf.feature_importances_

    agg: dict[str, float] = {}
    for name, importance in zip(names, imp):
        if name.startswith("num__"):
            original = name[5:]
        elif name.startswith("cat__"):
            stripped = name[5:]
            original = stripped
            for feat in CATEGORICAL_FEATURES:
                if stripped == feat or stripped.startswith(feat + "_"):
                    original = feat
                    break
        else:
            original = name
        agg[original] = agg.get(original, 0.0) + float(importance)

    df = pd.DataFrame([{"feature": k, "importance": v} for k, v in agg.items()])
    df["importance_pct"] = (df["importance"] / df["importance"].sum() * 100).round(2)
    return df.sort_values("importance", ascending=False).reset_index(drop=True)


def plot_aggregated_feature_importance(
    pipeline: Pipeline,
    title: str = "Feature Importance por variável clínica (importâncias OHE agregadas)",
    save_path: str | Path | None = None,
) -> plt.Axes:
    """Gráfico de barras com importâncias agregadas por feature original."""
    import seaborn as sns

    df = aggregate_feature_importance(pipeline)
    _, ax = plt.subplots(figsize=(9, 6))
    sns.barplot(data=df, y="feature", x="importance", hue="feature", ax=ax, palette="viridis", legend=False)
    for i, row in df.iterrows():
        ax.text(row["importance"] + 0.002, i, f"{row['importance_pct']:.1f}%", va="center", fontsize=8)
    ax.set_title(title)
    ax.set_xlabel("Importância total (Gini somada das colunas OHE)")
    ax.set_ylabel("")
    if save_path:
        ax.figure.savefig(save_path, dpi=120, bbox_inches="tight")
    return ax


def plot_feature_importance(
    pipeline: Pipeline,
    top_n: int = 15,
    title: str = "Feature Importance — Random Forest",
    ax: plt.Axes | None = None,
    save_path: str | Path | None = None,
) -> plt.Axes:
    """Gráfico de barras com importâncias do classificador."""
    import seaborn as sns

    df = get_feature_importance(pipeline, top_n=top_n)
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 6))
    sns.barplot(data=df, y="feature", x="importance", hue="feature", ax=ax, palette="viridis", legend=False)
    ax.set_title(title)
    ax.set_xlabel("Importância (Gini)")
    ax.set_ylabel("")
    if save_path:
        ax.figure.savefig(save_path, dpi=120, bbox_inches="tight")
    return ax


def compute_shap_values(
    pipeline: Pipeline,
    X: pd.DataFrame,
    max_samples: int = 200,
) -> tuple[Any, np.ndarray, np.ndarray, pd.DataFrame]:
    """
    SHAP TreeExplainer no classificador RF (dados já transformados).
    Retorna explainer, shap_values (classe positiva), feature names e X usado.
    """
    X_used = X.copy()
    if len(X_used) > max_samples:
        X_used = X_used.sample(max_samples, random_state=42)

    X_t, names = get_transformed_matrix(pipeline, X_used)
    clf = pipeline.named_steps["classifier"]
    explainer = shap.TreeExplainer(clf)
    shap_values = explainer.shap_values(X_t)

    if isinstance(shap_values, list):
        shap_pos = np.asarray(shap_values[1])
    elif getattr(shap_values, "ndim", 0) == 3:
        shap_pos = shap_values[:, :, 1]
    else:
        shap_pos = np.asarray(shap_values)

    return explainer, shap_pos, names, X_used


def plot_shap_summary(
    pipeline: Pipeline,
    X: pd.DataFrame,
    max_samples: int = 200,
    title: str = "SHAP — impacto nas previsões (classe risco)",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Summary plot (beeswarm) para classe positiva."""
    _, shap_pos, names, X_used = compute_shap_values(pipeline, X, max_samples=max_samples)
    X_t, _ = get_transformed_matrix(pipeline, X_used)

    plt.figure(figsize=(10, 7))
    shap.summary_plot(shap_pos, X_t, feature_names=names, show=False)
    plt.title(title)
    fig = plt.gcf()
    if save_path:
        fig.savefig(save_path, dpi=120, bbox_inches="tight")
    return fig


def plot_shap_bar(
    pipeline: Pipeline,
    X: pd.DataFrame,
    max_samples: int = 200,
    title: str = "SHAP — importância média |valor|",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Bar plot SHAP (média do valor absoluto)."""
    _, shap_pos, names, X_used = compute_shap_values(pipeline, X, max_samples=max_samples)
    X_t, _ = get_transformed_matrix(pipeline, X_used)

    plt.figure(figsize=(9, 6))
    shap.summary_plot(shap_pos, X_t, feature_names=names, plot_type="bar", show=False)
    plt.title(title)
    fig = plt.gcf()
    if save_path:
        fig.savefig(save_path, dpi=120, bbox_inches="tight")
    return fig
