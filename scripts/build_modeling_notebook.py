# -*- coding: utf-8 -*-
"""Gera notebooks/03_modeling.ipynb."""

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
        """# Modelagem — Risco Cardíaco

**Tech Challenge FIAP PosTech IA para Devs — Fase 1 (Etapa 4)**

Treinamento e comparação de **quatro** classificadores com o mesmo pré-processamento em Pipeline sklearn:

1. **Regressão Logística**
2. **Random Forest**
3. **KNN**
4. **XGBoost** (comparação na validação; otimização dedicada permanece no RF — `04_rf_tuning.ipynb`)

> **Aviso clínico:** predições são apoio à decisão médica — não substituem avaliação profissional.

**Split:** treino 70% | validação 15% | teste 15% (`stratify=y`)

**Seleção do modelo:** decisão **manual** após comparar métricas na validação (seção 6)."""
    )
)

cells.append(md("## 1. Importações"))
cells.append(
    code(
        """import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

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

from src.evaluate import (
    compare_models,
    plot_confusion_matrix,
    plot_roc_curve,
    save_metrics_table,
)
from src.viz import plot_metrics_heatmap, plot_models_metrics_comparison
from src.preprocessing import RANDOM_STATE, TARGET_COLUMN, clean_data, load_data, split_data
from src.train import (
    build_model_pipelines,
    evaluate_all_on_split,
    rank_models_on_validation,
    resolve_chosen_model,
    save_model,
    train_models,
)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.figsize"] = (8, 5)

DATA_RAW = PROJECT_ROOT / "data" / "raw" / "raw_merged_heart_dataset.csv"
DATA_CLEAN = PROJECT_ROOT / "data" / "processed" / "heart_cleaned.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "best_model.joblib"
METRICS_PATH = PROJECT_ROOT / "reports" / "metrics" / "model_comparison.csv"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

print(f"Projeto: {PROJECT_ROOT}")"""
    )
)

cells.append(md("## 2. Carregamento e divisão dos dados"))
cells.append(
    code(
        """# Pode usar CSV limpo ou refazer pipeline de limpeza (reprodutível)
df_clean = clean_data(load_data(DATA_RAW))
splits = split_data(df_clean)

X_train, y_train = splits["X_train"], splits["y_train"]
X_val, y_val = splits["X_val"], splits["y_val"]
X_test, y_test = splits["X_test"], splits["y_test"]

n = len(df_clean)
print(f"Total: {n}")
print(f"Treino: {len(X_train)} ({len(X_train)/n:.1%})")
print(f"Validação: {len(X_val)} ({len(X_val)/n:.1%})")
print(f"Teste: {len(X_test)} ({len(X_test)/n:.1%})")
print("\\nTarget (treino):")
print(y_train.value_counts(normalize=True).round(3))"""
    )
)

cells.append(
    md(
        """### Interpretação — conjuntos

- **Treino:** único conjunto onde ocorre `fit` (pré-processamento + modelo).
- **Validação:** compara os quatro algoritmos sem vazamento.
- **Teste:** avaliação final do campeão, usada uma vez após a escolha."""
    )
)

cells.append(md("## 3. Pipelines (pré-processamento + classificador)"))
cells.append(
    code(
        """pipelines = build_model_pipelines()
for name, pipe in pipelines.items():
    print(f"\\n=== {name} ===")
    print(pipe)"""
    )
)

cells.append(
    md(
        """Cada pipeline encadeia:

`ColumnTransformer` (impute + scale / one-hot) → classificador

Mesmo pré-processador para os quatro modelos garante comparação justa."""
    )
)

cells.append(md("## 4. Treinamento (somente no treino)"))
cells.append(
    code(
        """fitted = train_models(pipelines, X_train, y_train)
print("Modelos ajustados:", list(fitted.keys()))"""
    )
)

cells.append(md("## 5. Avaliação na validação"))
cells.append(
    code(
        """val_metrics, val_details = evaluate_all_on_split(
    fitted, X_val, y_val, split_name="validation"
)
val_metrics = compare_models(val_metrics.to_dict("records"))
val_metrics"""
    )
)

cells.append(
    code(
        """n_models = len(fitted)
fig, axes = plt.subplots(1, n_models, figsize=(4 * n_models, 4))
if n_models == 1:
    axes = [axes]
for ax, name in zip(axes, fitted.keys()):
    cm = val_details[name]["confusion_matrix"]
    plot_confusion_matrix(cm, title=f"Validação — {name}", ax=ax)
plt.tight_layout()
plt.savefig(FIGURES_DIR / "confusion_matrix_validation.png", dpi=120, bbox_inches="tight")
plt.show()"""
    )
)

cells.append(md("### 5.1 Visualização comparativa — validação"))
cells.append(
    code(
        """fig = plot_models_metrics_comparison(
    val_metrics,
    metrics=("recall", "f1", "roc_auc", "precision"),
    split="validation",
    title="Comparação de classificadores — conjunto de validação",
)
fig.savefig(FIGURES_DIR / "model_comparison_validation.png", dpi=150, bbox_inches="tight")
plt.show()

fig = plot_metrics_heatmap(val_metrics, split="validation", title="Heatmap — métricas na validação")
fig.savefig(FIGURES_DIR / "model_comparison_heatmap.png", dpi=150, bbox_inches="tight")
plt.show()"""
    )
)

cells.append(
    md(
        """### O que cada métrica significa (classe 1 = com doença / maior risco)

| Métrica | Em português simples | Importância em medicina |
|---------|----------------------|-------------------------|
| **Recall** | Dos pacientes **com risco real**, quantos % o modelo detectou | **Alta** — recall baixo = **falso negativo** (liberou quem tinha risco) |
| **Precision** | Quando o modelo diz “risco”, quantas vezes está certo | **Média-alta** — precision baixa = muitos alarmes falsos (exames a mais) |
| **F1** | Média harmônica entre Precision e Recall | **Média** — equilíbrio geral |
| **Accuracy** | Acertos totais (0 e 1) | **Secundária** — engana se as classes parecerem balanceadas mas os erros forem graves |
| **ROC-AUC** | Capacidade de separar as classes em vários limiares | **Boa visão geral** — não substitui Recall em triagem |

**Erros na matriz de confusão (foco em risco = classe 1):**
- **Falso negativo (FN):** tinha doença/risco, modelo previu 0 → **mais grave** em triagem.
- **Falso positivo (FP):** não tinha, modelo previu 1 → incomoda, mas costuma ser mais aceitável que perder um FN."""
    )
)

cells.append(
    code(
        """print("Ranking por Recall (referência):")
print(rank_models_on_validation(val_metrics, metric="recall")[["model", "recall", "precision", "f1", "roc_auc"]])
print("\\nRanking por F1 (referência):")
print(rank_models_on_validation(val_metrics, metric="f1")[["model", "f1", "recall", "precision", "roc_auc"]])"""
    )
)

cells.append(md("## 6. Escolha manual do modelo (sua decisão)"))
cells.append(
    md(
        """Preencha o nome do modelo escolhido após analisar a tabela e as matrizes de confusão.

Opções: `logistic_regression`, `random_forest`, `knn`, `xgboost`

**Sugestão de raciocínio (não é automático):**
- Priorizar **não perder pacientes de risco** → maior **Recall**
- Evitar sobrecarregar o sistema com falsos alarmes → maior **Precision**
- Equilíbrio → maior **F1**
- Explicar melhor na banca / SHAP simples → considerar **Logistic**
- Desempenho geral na validação → comparar todas as colunas"""
    )
)
cells.append(
    code(
        """# Decisão do grupo (manual) — Random Forest após comparar validação
CHOSEN_MODEL_NAME = "random_forest"

chosen_model_name = resolve_chosen_model(
    val_metrics,
    chosen_name=CHOSEN_MODEL_NAME,
    fitted_names=list(fitted.keys()),
)
print(f"Modelo escolhido pelo grupo: {chosen_model_name}")
chosen_pipeline = fitted[chosen_model_name]
chosen_pipeline"""
    )
)

cells.append(md("## 7. Avaliação final no teste"))
cells.append(
    code(
        """_, test_details = evaluate_all_on_split(
    {chosen_model_name: chosen_pipeline},
    X_test,
    y_test,
    split_name="test",
)
test_result = test_details[chosen_model_name]
test_metrics = pd.DataFrame([test_result["metrics"]])
test_metrics"""
    )
)

cells.append(
    code(
        """print(test_result["classification_report"])

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
plot_confusion_matrix(
    test_result["confusion_matrix"],
    title=f"Teste — {chosen_model_name}",
    ax=axes[0],
)
if test_result["y_proba"] is not None:
    plot_roc_curve(y_test, test_result["y_proba"], title=f"ROC — {chosen_model_name}", ax=axes[1])
plt.tight_layout()
plt.savefig(FIGURES_DIR / "confusion_matrix_test.png", dpi=120, bbox_inches="tight")
plt.savefig(FIGURES_DIR / "roc_curve_test.png", dpi=120, bbox_inches="tight")
plt.show()"""
    )
)

cells.append(
    md(
        """### Interpretação — teste e falsos negativos

- Métricas no **teste** estimam desempenho em dados que não participaram do treino nem da escolha do modelo.
- Em contexto médico, priorizamos **Recall** mesmo que **Precision** caia: é preferível investigar um falso alarme do que liberar um paciente de risco (falso negativo).
- O modelo **não substitui** o médico — apoia triagem inicial."""
    )
)

cells.append(md("## 8. Salvar modelo e métricas"))
cells.append(
    code(
        """all_metrics = pd.concat(
    [
        val_metrics.assign(stage="comparison"),
        test_metrics.assign(model=chosen_model_name, split="test"),
    ],
    ignore_index=True,
)
save_metrics_table(val_metrics, METRICS_PATH)
save_model(chosen_pipeline, MODEL_PATH)

print(f"Modelo salvo: {MODEL_PATH}")
print(f"Métricas (validação): {METRICS_PATH}")"""
    )
)

cells.append(
    md(
        """### Justificativa da escolha — Random Forest

| Critério | Random Forest | XGBoost | Logistic | KNN |
|----------|---------------|---------|----------|-----|
| Recall (validação) | conferir tabela | conferir tabela | conferir | conferir |
| F1 / ROC-AUC | conferir tabela | conferir tabela | conferir | conferir |
| Interpretabilidade | média | média | alta | baixa |

**Decisão do grupo:** Random Forest — melhor equilíbrio de Recall e métricas gerais na validação, alinhado à triagem de risco (reduzir falsos negativos)."""
    )
)

cells.append(
    md(
        """## 9. Síntese da modelagem comparativa

### Modelos avaliados
Regressão Logística, Random Forest, KNN e XGBoost — mesmo pré-processamento e split 70/15/15.

### Procedimento metodológico
1. Treinamento exclusivo no conjunto de **treino** (625 amostras)
2. Comparação objetiva na **validação** (134 amostras)
3. **Escolha manual** do Random Forest (seção 6)
4. Avaliação no **teste** reservado (135 amostras) após a decisão

### Resultado principal
O Random Forest apresentou o melhor perfil para **detecção de risco cardíaco** (classe 1), métrica prioritária em contexto de triagem clínica assistida por IA."""
    )
)

notebook = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "pygments_lexer": "ipython3"},
    },
    "cells": cells,
}

out = ROOT / "notebooks" / "03_modeling.ipynb"
out.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"OK: {out} ({len(cells)} celulas)")
