# -*- coding: utf-8 -*-
"""Otimização do Random Forest — Tech Challenge FIAP."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    auc,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline

from src.evaluate import compute_metrics, evaluate_pipeline
from src.preprocessing import RANDOM_STATE, build_preprocessor

# Escolha manual do threshold após análise na validação (notebook 04)
CHOSEN_THRESHOLD: float = 0.35

BASELINE_RF_PARAMS: dict[str, Any] = {
    "n_estimators": 100,
    "random_state": RANDOM_STATE,
    "n_jobs": 1,  # n_jobs=1 garante determinismo mesmo com random_state fixo
}

# Espaço de busca enxuto — adequado a ~600 linhas de treino (menos overfitting)
RF_PARAM_DISTRIBUTIONS: dict[str, list[Any]] = {
    "classifier__n_estimators": [100, 200, 300],
    "classifier__max_depth": [5, 8, 10, 12, 15],
    "classifier__min_samples_split": [2, 5, 10, 15],
    "classifier__min_samples_leaf": [2, 4, 8, 12],
    "classifier__max_features": ["sqrt", "log2"],
    "classifier__criterion": ["gini", "entropy"],
    "classifier__class_weight": [None, "balanced"],
}

# Parâmetros mais úteis para visualizar após a busca
KEY_PARAMS_FOR_PLOTS = [
    "max_depth",
    "min_samples_leaf",
    "n_estimators",
    "criterion",
    "class_weight",
]


def build_rf_pipeline(**classifier_kwargs: Any) -> Pipeline:
    """Pipeline pré-processamento + Random Forest."""
    params = {**BASELINE_RF_PARAMS, **classifier_kwargs}
    return Pipeline(
        [
            ("preprocessor", build_preprocessor()),
            ("classifier", RandomForestClassifier(**params)),
        ]
    )


def get_proba_positive(pipeline: Pipeline, X: pd.DataFrame) -> np.ndarray:
    """Probabilidade da classe 1 (risco)."""
    return pipeline.predict_proba(X)[:, 1]


def predict_with_threshold(proba: np.ndarray, threshold: float) -> np.ndarray:
    return (proba >= threshold).astype(int)


def evaluate_at_threshold(
    y_true: pd.Series | np.ndarray,
    proba: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    y_pred = predict_with_threshold(proba, threshold)
    return compute_metrics(y_true, y_pred, proba)


def evaluate_on_splits(
    pipeline: Pipeline,
    splits: dict[str, Any],
    split_names: tuple[str, ...] = ("train", "validation", "test"),
    threshold: float = 0.5,
    model_label: str = "random_forest",
) -> pd.DataFrame:
    """Métricas em treino/validação/teste (útil para overfitting)."""
    rows: list[dict[str, Any]] = []
    mapping = {
        "train": ("X_train", "y_train"),
        "validation": ("X_val", "y_val"),
        "test": ("X_test", "y_test"),
    }
    for name in split_names:
        x_key, y_key = mapping[name]
        proba = get_proba_positive(pipeline, splits[x_key])
        metrics = evaluate_at_threshold(splits[y_key], proba, threshold)
        rows.append({"model": model_label, "split": name, "threshold": threshold, **metrics})
    return pd.DataFrame(rows)


def diagnose_fit_quality(metrics_df: pd.DataFrame, model_label: str) -> dict[str, str]:
    """
    Heurística simples treino vs validação.
    - treino >> validação em F1 → possível overfitting
    - treino e validação baixos → possível underfitting
    """
    sub = metrics_df[metrics_df["model"] == model_label]
    train_f1 = float(sub.loc[sub["split"] == "train", "f1"].iloc[0])
    val_f1 = float(sub.loc[sub["split"] == "validation", "f1"].iloc[0])
    gap = train_f1 - val_f1

    if gap > 0.12:
        fit_msg = "Possível **overfitting** (F1 treino bem maior que validação)."
    elif train_f1 < 0.65 and val_f1 < 0.65:
        fit_msg = "Possível **underfitting** (F1 baixo em treino e validação)."
    else:
        fit_msg = "Generalização **razoável** (gap treino-validação moderado)."

    return {
        "train_f1": f"{train_f1:.3f}",
        "val_f1": f"{val_f1:.3f}",
        "gap": f"{gap:.3f}",
        "interpretation": fit_msg,
    }


def cv_results_to_dataframe(search: RandomizedSearchCV) -> pd.DataFrame:
    """Organiza resultados do RandomizedSearchCV para tabelas e gráficos."""
    df = pd.DataFrame(search.cv_results_)
    rename = {
        "mean_test_score": "recall_cv_mean",
        "std_test_score": "recall_cv_std",
        "rank_test_score": "recall_cv_rank",
    }
    df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})

    param_cols = [c for c in df.columns if c.startswith("param_")]
    for col in param_cols:
        short = col.replace("param_classifier__", "")
        df[short] = df[col].apply(lambda x: str(x) if x is not None else "None")

    keep = (
        ["recall_cv_mean", "recall_cv_std", "recall_cv_rank"]
        + [c.replace("param_classifier__", "") for c in param_cols]
    )
    keep = [c for c in keep if c in df.columns]
    return df[keep].sort_values("recall_cv_mean", ascending=False).reset_index(drop=True)


def plot_top_cv_results(
    search: RandomizedSearchCV,
    top_n: int = 10,
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Barras horizontais — melhores combinações por Recall médio na CV."""
    import seaborn as sns

    df = cv_results_to_dataframe(search).head(top_n).copy()
    df["label"] = df.apply(
        lambda r: f"depth={r.get('max_depth', '?')} | leaf={r.get('min_samples_leaf', '?')} | "
        f"trees={r.get('n_estimators', '?')}",
        axis=1,
    )
    if ax is None:
        _, ax = plt.subplots(figsize=(9, max(4, top_n * 0.45)))
    sns.barplot(data=df, y="label", x="recall_cv_mean", hue="label", ax=ax, legend=False)
    ax.set_xlabel("Recall médio (validação cruzada no treino)")
    ax.set_ylabel("Combinação (resumo)")
    ax.set_title(f"Top {top_n} combinações — RandomizedSearchCV (scoring=recall)")
    ax.set_xlim(0, 1)
    return ax


def plot_hyperparameter_effect(
    search: RandomizedSearchCV,
    param: str,
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """
    Boxplot do F1 (CV) por valor de um hiperparâmetro.
    Ajuda a ver tendência (ex.: max_depth menor → generaliza melhor?).
    """
    import seaborn as sns

    full_key = f"classifier__{param}" if not param.startswith("classifier__") else param
    short = param.replace("classifier__", "")

    df = pd.DataFrame(search.cv_results_)
    score_col = "mean_test_score"
    if full_key not in df.columns:
        raise ValueError(f"Parâmetro '{param}' não encontrado em cv_results_.")

    plot_df = pd.DataFrame(
        {
            short: df[full_key].apply(lambda x: str(x) if x is not None else "None"),
            "recall_cv": df[score_col],
        }
    )
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))
    order = (
        plot_df.groupby(short)["recall_cv"]
        .median()
        .sort_values(ascending=False)
        .index.tolist()
    )
    sns.boxplot(data=plot_df, x=short, y="recall_cv", order=order, ax=ax, color="#2a9d8f")
    sns.stripplot(
        data=plot_df,
        x=short,
        y="recall_cv",
        order=order,
        ax=ax,
        color="#264653",
        alpha=0.5,
        size=4,
    )
    ax.set_xlabel(short)
    ax.set_ylabel("Recall médio (CV)")
    ax.set_title(f"Efeito de `{short}` no desempenho")
    ax.set_ylim(0, 1)
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    return ax


def plot_hyperparameter_grid(
    search: RandomizedSearchCV,
    params: list[str] | None = None,
) -> plt.Figure:
    """Vários gráficos de efeito marginal (um painel por hiperparâmetro)."""
    params = params or KEY_PARAMS_FOR_PLOTS
    n = len(params)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4))
    if n == 1:
        axes = [axes]
    for ax, param in zip(axes, params):
        try:
            plot_hyperparameter_effect(search, param, ax=ax)
        except ValueError:
            ax.set_visible(False)
    fig.tight_layout()
    return fig


def run_randomized_search(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_iter: int = 20,
    cv: int = 5,
    scoring: str = "recall",
    random_state: int = RANDOM_STATE,
) -> RandomizedSearchCV:
    """Busca de hiperparâmetros somente no treino (CV interna).

    scoring='recall' alinha a otimização com o objetivo clínico declarado:
    minimizar falsos negativos em triagem cardíaca.
    """
    pipeline = build_rf_pipeline()
    search = RandomizedSearchCV(
        pipeline,
        param_distributions=RF_PARAM_DISTRIBUTIONS,
        n_iter=n_iter,
        cv=cv,
        scoring=scoring,
        random_state=random_state,
        n_jobs=1,  # n_jobs=1 garante determinismo com random_state fixo
        refit=True,
        verbose=1,
    )
    search.fit(X_train, y_train)
    return search


def compare_rf_variants(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    variants: list[dict[str, Any]],
) -> pd.DataFrame:
    """Treina variantes (ex.: criterion ou class_weight) e avalia na validação."""
    rows: list[dict[str, Any]] = []
    for spec in variants:
        spec = dict(spec)
        label = spec.pop("label")
        pipe = build_rf_pipeline(**spec)
        pipe.fit(X_train, y_train)
        proba = get_proba_positive(pipe, X_val)
        metrics = evaluate_at_threshold(y_val, proba, threshold=0.5)
        rows.append({"variant": label, **metrics})
    return pd.DataFrame(rows)


def threshold_sweep(
    y_true: pd.Series | np.ndarray,
    proba: np.ndarray,
    thresholds: list[float] | None = None,
) -> pd.DataFrame:
    """Tabela de métricas por limiar de decisão."""
    thresholds = thresholds or [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]
    rows = []
    for t in thresholds:
        m = evaluate_at_threshold(y_true, proba, t)
        rows.append({"threshold": t, **m})
    return pd.DataFrame(rows)


def plot_precision_recall_curve(
    y_true: pd.Series | np.ndarray,
    proba: np.ndarray,
    title: str = "Curva Precision-Recall",
    ax: plt.Axes | None = None,
) -> plt.Axes:
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 5))
    precision, recall, _ = precision_recall_curve(y_true, proba)
    pr_auc = auc(recall, precision)
    ax.plot(recall, precision, label=f"PR-AUC = {pr_auc:.3f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title)
    ax.legend(loc="best")
    return ax


def plot_roc(
    y_true: pd.Series | np.ndarray,
    proba: np.ndarray,
    title: str = "Curva ROC",
    ax: plt.Axes | None = None,
) -> plt.Axes:
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 5))
    fpr, tpr, _ = roc_curve(y_true, proba)
    roc = roc_auc_score(y_true, proba)
    ax.plot(fpr, tpr, label=f"ROC-AUC = {roc:.3f}")
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8)
    ax.set_xlabel("Falso positivo")
    ax.set_ylabel("Verdadeiro positivo (Recall)")
    ax.set_title(title)
    ax.legend(loc="lower right")
    return ax


def get_feature_importance(
    pipeline: Pipeline,
    top_n: int = 15,
) -> pd.DataFrame:
    """Ranking de importâncias após o Pipeline (features já transformadas)."""
    pre = pipeline.named_steps["preprocessor"]
    clf = pipeline.named_steps["classifier"]
    names = pre.get_feature_names_out()
    imp = clf.feature_importances_
    df = pd.DataFrame({"feature": names, "importance": imp})
    return df.sort_values("importance", ascending=False).head(top_n)


def improvement_table(
    baseline: dict[str, float],
    optimized: dict[str, float],
) -> pd.DataFrame:
    """Compara métricas e calcula ganho percentual."""
    rows = []
    for key in baseline:
        b, o = baseline[key], optimized[key]
        delta = o - b
        pct = (delta / b * 100) if b else 0.0
        rows.append(
            {
                "metric": key,
                "baseline": round(b, 4),
                "optimized": round(o, 4),
                "delta": round(delta, 4),
                "delta_pct": round(pct, 2),
            }
        )
    return pd.DataFrame(rows)
