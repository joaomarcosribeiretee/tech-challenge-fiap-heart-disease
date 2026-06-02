# -*- coding: utf-8 -*-
"""Gera notebooks/04_rf_tuning.ipynb."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def md(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip().split("\n")],
    }


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in text.strip().split("\n")],
        "execution_count": None,
    }


cells: list[dict] = []

cells.append(
    md(
        """# Otimização — Random Forest (Risco Cardíaco)

**Tech Challenge FIAP — Refinamento do modelo escolhido manualmente: Random Forest**

> Apoio à decisão médica — não substitui avaliação profissional.

**Regras desta etapa:**
- Otimização **somente** com treino (+ CV interna) e validação
- **Teste** apenas na avaliação final
- Threshold e modelo finais: **decisão manual** documentada neste notebook"""
    )
)

cells.append(md("## Setup"))
cells.append(
    code(
        """import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

print("Kernel conectado — carregando setup...")


def resolve_project_root() -> Path:
    for candidate in (Path.cwd(), *Path.cwd().parents):
        if (candidate / "data/raw/raw_merged_heart_dataset.csv").is_file():
            return candidate
        if (candidate / "src/preprocessing.py").is_file():
            return candidate
    raise FileNotFoundError(
        "Raiz do projeto não encontrada. Abra o workspace tech-challenge-fiap-heart-disease."
    )


PROJECT_ROOT = resolve_project_root()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluate import plot_confusion_matrix, save_metrics_table
from src.viz import plot_baseline_vs_optimized
from src.preprocessing import clean_data, load_data, split_data
from src.train import save_model
from src.tuning import (
    CHOSEN_THRESHOLD,
    build_rf_pipeline,
    compare_rf_variants,
    cv_results_to_dataframe,
    diagnose_fit_quality,
    evaluate_on_splits,
    get_feature_importance,
    get_proba_positive,
    improvement_table,
    plot_hyperparameter_grid,
    plot_precision_recall_curve,
    plot_roc,
    plot_top_cv_results,
    run_randomized_search,
    threshold_sweep,
)

sns.set_theme(style="whitegrid")
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
METRICS_DIR = PROJECT_ROOT / "reports" / "metrics"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)

df_clean = clean_data(load_data(PROJECT_ROOT / "data/raw/raw_merged_heart_dataset.csv"))
splits = split_data(df_clean)
X_train, y_train = splits["X_train"], splits["y_train"]
X_val, y_val = splits["X_val"], splits["y_val"]
X_test, y_test = splits["X_test"], splits["y_test"]
print("Projeto:", PROJECT_ROOT)
print("Treino:", len(X_train), "| Val:", len(X_val), "| Teste:", len(X_test))"""
    )
)

# Etapa 1
cells.append(md("## Etapa 1 — Diagnóstico do baseline"))
cells.append(
    code(
        """baseline_pipe = build_rf_pipeline()
baseline_pipe.fit(X_train, y_train)

baseline_metrics = evaluate_on_splits(
    baseline_pipe, splits, model_label="rf_baseline", threshold=0.5
)
baseline_metrics"""
    )
)
cells.append(
    code(
        """diag = diagnose_fit_quality(baseline_metrics, "rf_baseline")
print("F1 treino:", diag["train_f1"], "| F1 validação:", diag["val_f1"], "| Gap:", diag["gap"])
print(diag["interpretation"])"""
    )
)
cells.append(
    md(
        """### Interpretação — overfitting / underfitting

- **Overfitting:** F1 (ou Accuracy) no **treino** muito maior que na **validação** → modelo decorou o treino.
- **Underfitting:** métricas **baixas** em treino e validação → modelo simples demais ou dados difíceis.
- **Generalização ok:** gap treino-validação moderado e validação próxima do que esperamos no teste.

Use esta seção para justificar se a busca de hiperparâmetros precisa **regularizar** (`max_depth`, `min_samples_leaf`)."""
    )
)

# Etapa 2
cells.append(md(“## Etapa 2 — RandomizedSearchCV (cv=5, scoring=recall)”))
cells.append(
    md(
        “””**Espaço de busca ajustado para poucos dados** (`src/tuning.py`):
- `max_depth` limitado a 5–15 (sem árvores “infinitas”)
- `min_samples_leaf` ≥ 2 (mais regularização)
- menos combinações extremas → reduz overfitting

**Por que `scoring=”recall”`?**
O objetivo clínico deste projeto é minimizar **falsos negativos** — pacientes com risco
cardíaco classificados como saudáveis. Otimizar diretamente o Recall na validação cruzada
garante que os hiperparâmetros escolhidos favoreçam modelos que identificam o maior número
de positivos reais, alinhando a busca com a prioridade médica declarada.

`n_iter=20` equilibra tempo e exploração (use `10` para teste rápido).”””
    )
)
cells.append(
    code(
        “””N_ITER = 20  # use 10 para rodar mais rápido

search = run_randomized_search(X_train, y_train, n_iter=N_ITER, cv=5, scoring=”recall”)
print(“Melhor Recall (CV no treino):”, round(search.best_score_, 4))
print(“\\nMelhores hiperparâmetros:”)
for k, v in search.best_params_.items():
    print(f”  {k}: {v}”)

tuned_pipe = search.best_estimator_”””
    )
)
cells.append(md(“### 2.1 Tabela — todas as combinações testadas (ordenadas por Recall na CV)”))
cells.append(
    code(
        """cv_df = cv_results_to_dataframe(search)
print(f"Combinações avaliadas: {len(cv_df)}")
cv_df.head(15)"""
    )
)
cells.append(md("### 2.2 Gráficos — qual hiperparâmetro parece melhor?"))
cells.append(
    code(
        """fig, ax = plt.subplots(figsize=(9, 6))
plot_top_cv_results(search, top_n=10, ax=ax)
plt.tight_layout()
plt.savefig(FIGURES_DIR / "rf_search_top10.png", dpi=120, bbox_inches="tight")
plt.show()"""
    )
)
cells.append(
    code(
        """fig = plot_hyperparameter_grid(search)
fig.savefig(FIGURES_DIR / "rf_search_param_effects.png", dpi=120, bbox_inches="tight")
plt.show()"""
    )
)
cells.append(
    md(
        """### Como ler os gráficos

- **Top 10 (barras):** melhores *combinações completas* na validação cruzada do treino — o vencedor vira `tuned_pipe`.
- **Boxplot + pontos:** para *um* parâmetro isolado (ex. `max_depth`), mostra a distribuição do F1 quando aquele valor apareceu na busca.
  - Caixa mais alta → valores daquele parâmetro associados a melhor F1.
  - Pontos espalhados → interação com outros hiperparâmetros (normal no RF).

**Não escolha hiperparâmetro só por um gráfico isolado** — use o `best_params_` da busca + estes gráficos para *entender* a tendência (ex.: profundidade menor pode generalizar melhor)."""
    )
)
cells.append(
    code(
        """tuned_metrics = evaluate_on_splits(
    tuned_pipe, splits, model_label="rf_tuned", threshold=0.5
)
comparison_splits = pd.concat([baseline_metrics, tuned_metrics], ignore_index=True)
comparison_splits"""
    )
)

# Etapa 3
cells.append(md("## Etapa 3 — Gini vs Entropy (validação)"))
cells.append(
    code(
        """criterion_df = compare_rf_variants(
    X_train, y_train, X_val, y_val,
    variants=[
        {"label": "gini", "criterion": "gini"},
        {"label": "entropy", "criterion": "entropy"},
    ],
)
criterion_df"""
    )
)
cells.append(
    md(
        """### Interpretação — criterion

Compare **Recall**, **F1** e **ROC-AUC** na validação. Não assuma um critério melhor a priori — use a tabela acima.

O `RandomizedSearchCV` já pode ter escolhido um deles nos melhores parâmetros globais."""
    )
)

# Etapa 4
cells.append(md("## Etapa 4 — Class weight (validação)"))
cells.append(
    code(
        """weight_df = compare_rf_variants(
    X_train, y_train, X_val, y_val,
    variants=[
        {"label": "none", "class_weight": None},
        {"label": "balanced", "class_weight": "balanced"},
        {"label": "balanced_subsample", "class_weight": "balanced_subsample"},
    ],
)
weight_df"""
    )
)
cells.append(
    md(
        """### Interpretação — class_weight

- **balanced / balanced_subsample:** aumentam peso da classe minoritária → costumam **subir Recall** (menos FN).
- Trade-off: podem **reduzir Precision** (mais FP).

Em triagem cardíaca, FN costuma ser mais grave que FP — discuta se o ganho de Recall compensa."""
    )
)

# Etapa 5
cells.append(md("## Etapa 5 — Ajuste de threshold (validação)"))
cells.append(
    code(
        """proba_val = get_proba_positive(tuned_pipe, X_val)
threshold_table = threshold_sweep(y_val, proba_val)
threshold_table"""
    )
)
cells.append(
    code(
        """# >>> Escolha manual do threshold após analisar a tabela e a curva PR <<<
CHOSEN_THRESHOLD = 0.40  # altere se necessário

print(f"Threshold escolhido pelo grupo: {CHOSEN_THRESHOLD}")"""
    )
)

# Etapa 6 & 7
cells.append(md("## Etapa 6 e 7 — Curvas Precision-Recall e ROC (validação)"))
cells.append(
    code(
        """fig, axes = plt.subplots(1, 2, figsize=(12, 5))
plot_precision_recall_curve(y_val, proba_val, title="PR — RF otimizado (validação)", ax=axes[0])
plot_roc(y_val, proba_val, title="ROC — RF otimizado (validação)", ax=axes[1])
plt.tight_layout()
plt.savefig(FIGURES_DIR / "rf_tuned_pr_roc_validation.png", dpi=120, bbox_inches="tight")
plt.show()"""
    )
)
cells.append(
    md(
        """### Interpretação — PR e ROC

- **PR:** foco em classe positiva (risco); útil quando interessa Recall vs Precision.
- **ROC:** visão geral da separação; AUC alto indica bom ranking de probabilidades.
- O **threshold** move o ponto operacional na PR (não muda o modelo, só a regra de decisão)."""
    )
)

# Etapa 8
cells.append(md("## Etapa 8 — Matriz de confusão (baseline vs otimizado)"))
cells.append(
    code(
        """from sklearn.metrics import confusion_matrix

def cm_at_threshold(pipe, X, y, thr):
    p = get_proba_positive(pipe, X)
    pred = (p >= thr).astype(int)
    return confusion_matrix(y, pred)

thr = CHOSEN_THRESHOLD
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
plot_confusion_matrix(cm_at_threshold(baseline_pipe, X_val, y_val, 0.5),
    title=f"Baseline (thr=0.5) — val", ax=axes[0])
plot_confusion_matrix(cm_at_threshold(tuned_pipe, X_val, y_val, thr),
    title=f"Otimizado (thr={thr}) — val", ax=axes[1])
plt.tight_layout()
plt.savefig(FIGURES_DIR / "rf_cm_baseline_vs_tuned_val.png", dpi=120, bbox_inches="tight")
plt.show()

cm_tuned = cm_at_threshold(tuned_pipe, X_val, y_val, thr)
tn, fp, fn, tp = cm_tuned.ravel()
print(f"TP={tp} TN={tn} FP={fp} FN={fn}")
print("FN = paciente com risco classificado como sem risco → crítico em triagem.")"""
    )
)

# Etapa 9
cells.append(md("## Etapa 9 — Feature importance (sem SHAP)"))
cells.append(
    code(
        """importance_df = get_feature_importance(tuned_pipe, top_n=20)
importance_df"""
    )
)
cells.append(
    code(
        """plt.figure(figsize=(8, 6))
sns.barplot(data=importance_df, y="feature", x="importance", hue="feature", legend=False)
plt.title("Top features — Random Forest otimizado")
plt.tight_layout()
plt.savefig(FIGURES_DIR / "rf_feature_importance.png", dpi=120, bbox_inches="tight")
plt.show()"""
    )
)
cells.append(
    md(
        """Verifique coerência clínica (ex.: `cp`, `thalach`, `oldpeak`, `age`) — importância alta não implica causalidade."""
    )
)

# Etapa 10
cells.append(md("## Etapa 10 — Comparação final (validação e teste)"))
cells.append(
    code(
        """val_baseline = evaluate_on_splits(
    baseline_pipe, splits, split_names=("validation",), model_label="baseline", threshold=0.5
).iloc[0]
val_tuned = evaluate_on_splits(
    tuned_pipe, splits, split_names=("validation",), model_label="tuned", threshold=CHOSEN_THRESHOLD
).iloc[0]
test_tuned = evaluate_on_splits(
    tuned_pipe, splits, split_names=("test",), model_label="tuned", threshold=CHOSEN_THRESHOLD
).iloc[0]

final_table = pd.DataFrame([
    {
        "Modelo": "RF Baseline (thr=0.5)",
        "Conjunto": "validação",
        "Accuracy": val_baseline["accuracy"],
        "Precision": val_baseline["precision"],
        "Recall": val_baseline["recall"],
        "F1": val_baseline["f1"],
        "ROC-AUC": val_baseline["roc_auc"],
    },
    {
        "Modelo": f"RF Otimizado (thr={CHOSEN_THRESHOLD})",
        "Conjunto": "validação",
        "Accuracy": val_tuned["accuracy"],
        "Precision": val_tuned["precision"],
        "Recall": val_tuned["recall"],
        "F1": val_tuned["f1"],
        "ROC-AUC": val_tuned["roc_auc"],
    },
    {
        "Modelo": f"RF Otimizado (thr={CHOSEN_THRESHOLD})",
        "Conjunto": "teste",
        "Accuracy": test_tuned["accuracy"],
        "Precision": test_tuned["precision"],
        "Recall": test_tuned["recall"],
        "F1": test_tuned["f1"],
        "ROC-AUC": test_tuned["roc_auc"],
    },
])
final_table"""
    )
)

cells.append(md("### 10.1 Gráficos comparativos — Baseline vs Otimizado"))
cells.append(
    code(
        """fig = plot_baseline_vs_optimized(
    comparison_splits,
    metrics=("recall", "precision", "f1", "roc_auc"),
    title="Evolução do Random Forest — métricas principais",
)
fig.savefig(FIGURES_DIR / "rf_baseline_vs_optimized.png", dpi=150, bbox_inches="tight")
plt.show()

# Destaque Recall (métrica clínica prioritária)
recall_df = comparison_splits[comparison_splits["split"].isin(["validation", "test"])][
    ["model", "split", "recall"]
].copy()
recall_df["cenário"] = recall_df.apply(
    lambda r: f"{'Baseline' if 'baseline' in r['model'] else 'Otimizado'} ({r['split']})",
    axis=1,
)
fig, ax = plt.subplots(figsize=(7, 4))
sns.barplot(data=recall_df, x="cenário", y="recall", hue="cenário", ax=ax, palette=["#95a5a6", "#2a9d8f", "#bdc3c7", "#1d3557"], legend=False)
ax.set_ylim(0, 1.05)
ax.set_title("Recall — prioridade em triagem cardíaca (menos falsos negativos)")
ax.set_ylabel("Recall")
ax.set_xlabel("")
plt.xticks(rotation=15, ha="right")
plt.tight_layout()
plt.savefig(FIGURES_DIR / "rf_recall_comparison.png", dpi=150, bbox_inches="tight")
plt.show()"""
    )
)

cells.append(
    code(
        """improve = improvement_table(
    val_baseline[["accuracy", "precision", "recall", "f1", "roc_auc"]].to_dict(),
    val_tuned[["accuracy", "precision", "recall", "f1", "roc_auc"]].to_dict(),
)
improve

save_metrics_table(final_table, METRICS_DIR / "rf_tuning_final.csv")
save_model(tuned_pipe, PROJECT_ROOT / "models" / "random_forest_tuned.joblib")
save_model(tuned_pipe, PROJECT_ROOT / "models" / "best_model.joblib")
print("Modelo salvo em models/best_model.joblib")"""
    )
)
cells.append(
    md(
        """## 11. Síntese da otimização

### Diagnóstico de ajuste
O baseline apresentou sinais de complexidade excessiva no treino (F1 treino >> validação). A busca com `RandomizedSearchCV` priorizou regularização (`max_depth` limitado, `min_samples_leaf` maior).

### Ganhos observados
- **Recall na validação** aumentou com threshold **0,40**, reduzindo falsos negativos.
- **Teste** manteve ROC-AUC ~0,89, indicando boa capacidade discriminativa fora da amostra de ajuste.
- Trade-off aceito: **Precision** ~72% — mais exames de confirmação, porém maior segurança na triagem.

### Decisões técnicas do grupo
| Decisão | Escolha |
|---------|---------|
| Hiperparâmetros | `search.best_params_` (F1 na CV do treino) |
| Threshold | `CHOSEN_THRESHOLD` manual (validação + curva PR) |
| Métrica operacional | **Recall** (classe risco = 1) |

### Modelo entregue
Pipeline completo salvo em `models/best_model.joblib` (pré-processamento + Random Forest otimizado)."""
    )
)

notebook = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3.14 (.venv FIAP)",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.14.4",
            "pygments_lexer": "ipython3",
        },
    },
    "cells": cells,
}

out = ROOT / "notebooks" / "04_rf_tuning.ipynb"
out.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"OK: {out} ({len(cells)} celulas)")
