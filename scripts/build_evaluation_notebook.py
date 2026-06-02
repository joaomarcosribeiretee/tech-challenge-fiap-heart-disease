# -*- coding: utf-8 -*-
"""Gera notebooks/05_evaluation_explainability.ipynb — Tech Challenge (entrega final)."""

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
        """# Avaliação Final, Explicabilidade e Discussão Crítica

**Tech Challenge FIAP PosTech IA para Devs — Fase 1 (Entrega)**

Sistema de apoio à análise de **risco cardíaco** por classificação binária supervisionada.

> **Aviso ético-clínico:** este modelo é uma **ferramenta de apoio à triagem**. O(a) **médico(a) sempre tem a palavra final** no diagnóstico e na conduta — a IA não substitui julgamento profissional.

**Modelo em produção acadêmica:** Random Forest otimizado (`models/best_model.joblib`)  
**Threshold operacional:** definido na otimização (`CHOSEN_THRESHOLD`)"""
    )
)

cells.append(md("## 1. Configuração"))
cells.append(
    code(
        """# Célula leve — só confirma que o kernel conectou (rode esta PRIMEIRO)
import sys
from pathlib import Path

print("Kernel OK:", sys.executable, flush=True)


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

print("Projeto:", PROJECT_ROOT, flush=True)"""
    )
)
cells.append(
    code(
        """import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.evaluate import (
    compute_metrics,
    plot_confusion_matrix,
    plot_roc_curve,
    save_metrics_table,
)
from src.preprocessing import clean_data, load_data, split_data
from src.tuning import CHOSEN_THRESHOLD, get_proba_positive
from src.train import load_model

sns.set_theme(style="whitegrid", context="talk")
plt.rcParams["figure.figsize"] = (10, 6)
plt.rcParams["figure.dpi"] = 100

FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
METRICS_DIR = PROJECT_ROOT / "reports" / "metrics"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = PROJECT_ROOT / "models" / "best_model.joblib"
if not MODEL_PATH.is_file():
    raise FileNotFoundError(
        f"Modelo não encontrado: {MODEL_PATH}\\n"
        "Execute o notebook 04_rf_tuning.ipynb até o final antes deste notebook."
    )

print("Carregando modelo...", flush=True)
pipeline = load_model(MODEL_PATH)
df_clean = clean_data(load_data(PROJECT_ROOT / "data/raw/raw_merged_heart_dataset.csv"))
splits = split_data(df_clean)

X_train, y_train = splits["X_train"], splits["y_train"]
X_test, y_test = splits["X_test"], splits["y_test"]
THR = CHOSEN_THRESHOLD

print(f"Modelo carregado | Threshold: {THR}")
print(f"Treino: {len(X_train)} | Teste: {len(X_test)}")"""
    )
)

cells.append(md("## 2. Treinamento no conjunto de treino"))
cells.append(
    code(
        """# Modelo já treinado e salvo após otimização; re-fit garante alinhamento com o notebook
pipeline.fit(X_train, y_train)
print("Pipeline ajustado no conjunto de treino.")"""
    )
)
cells.append(
    md(
        """O treinamento utiliza **apenas** as 625 amostras de treino (70%). Validação e teste não participam do `fit`, evitando vazamento de informação."""
    )
)

cells.append(md("## 3. Avaliação no conjunto de teste"))
cells.append(
    code(
        """proba_test = get_proba_positive(pipeline, X_test)
y_pred_test = (proba_test >= THR).astype(int)

test_metrics = compute_metrics(y_test, y_pred_test, proba_test)
test_df = pd.DataFrame([test_metrics])
test_df.index = ["Random Forest (teste)"]
test_df"""
    )
)
cells.append(
    code(
        """%matplotlib inline
from sklearn.metrics import classification_report, confusion_matrix

print(classification_report(y_test, y_pred_test, target_names=["Sem risco (0)", "Com risco (1)"]))
cm_test = confusion_matrix(y_test, y_pred_test)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
plot_confusion_matrix(cm_test, title=f"Matriz de confusão — teste (thr={THR})", ax=axes[0])
plot_roc_curve(y_test, proba_test, title="Curva ROC — teste", ax=axes[1])
plt.tight_layout()
plt.savefig(FIGURES_DIR / "final_test_confusion_roc.png", dpi=150, bbox_inches="tight")
plt.show()

tn, fp, fn, tp = cm_test.ravel()
print(f"TP={tp} | TN={tn} | FP={fp} | FN={fn}")
print(f"Falsos negativos (FN): {fn} pacientes com risco classificados como sem risco.")"""
    )
)

cells.append(md("## 4. Escolha da métrica — contexto médico"))
cells.append(
    md(
        """| Métrica | Por que importa | Peso neste projeto |
|---------|-----------------|-------------------|
| **Recall** | Mede quantos pacientes com **risco real** foram identificados | **Principal** — FN é o erro mais grave em triagem |
| **Precision** | Confiabilidade quando o modelo alerta risco | Secundária — FP gera investigação extra, porém menos crítico que FN |
| **F1** | Equilíbrio Precision/Recall | Usada na otimização de hiperparâmetros |
| **Accuracy** | Acertos globais | Complementar — classes ~50/50, mas não captura gravidade do FN |
| **ROC-AUC** | Qualidade do ranqueamento probabilístico | Indicador geral de separação entre classes |

**Conclusão:** em triagem de risco cardíaco, priorizamos **Recall** e calibramos o **threshold** para reduzir falsos negativos, aceitando maior taxa de falsos positivos (investigações adicionais)."""
    )
)

cells.append(md("## 5. Feature Importance"))
cells.append(
    code(
        """from src.explainability import plot_feature_importance

fig, ax = plt.subplots(figsize=(10, 7))
plot_feature_importance(
    pipeline,
    top_n=15,
    title="Variáveis mais influentes — Random Forest",
    ax=ax,
    save_path=FIGURES_DIR / "final_feature_importance.png",
)
plt.show()"""
    )
)
cells.append(
    md(
        """### Interpretação clínica (exploratória)

Variáveis como **tipo de dor torácica (`cp`)**, **frequência cardíaca máxima (`thalach`)**, **depressão ST (`oldpeak`)** e **inclinação ST (`slope`)** costumam aparecer entre as mais relevantes — coerente com a literatura de avaliação cardiológica.

Importância alta **não implica causalidade**; indica associação estatística na base estudada."""
    )
)

cells.append(md("## 6. Explicabilidade com SHAP"))
cells.append(
    code(
        """from src.explainability import plot_shap_bar, plot_shap_summary

# Amostra do teste para SHAP (pode levar ~30s)
X_shap = X_test.copy()
max_shap = min(100, len(X_shap))
print(f"Calculando SHAP ({max_shap} amostras)...")

fig = plot_shap_summary(
    pipeline,
    X_shap,
    max_samples=max_shap,
    title="SHAP — direção do impacto na classe risco (teste)",
    save_path=FIGURES_DIR / "final_shap_summary.png",
)
plt.show()

fig = plot_shap_bar(
    pipeline,
    X_shap,
    max_samples=max_shap,
    title="SHAP — importância média absoluta",
    save_path=FIGURES_DIR / "final_shap_bar.png",
)
plt.show()
print("SHAP concluído.")"""
    )
)
cells.append(
    md(
        """### Como ler SHAP

- **Vermelho / valores altos** na feature: tendem a **empurrar** a predição para maior probabilidade de risco (classe 1).
- **Azul / valores baixos:** tendem a **reduzir** o score de risco.
- O summary plot mostra **padrão global**; casos individuais podem divergir.

SHAP complementa a feature importance ao mostrar **direção** do efeito, não só magnitude."""
    )
)

cells.append(md("## 7. Discussão crítica — uso na prática"))
cells.append(
    md(
        """### O modelo pode ser utilizado na prática?

**Como apoio à triagem**, em ambiente controlado e com supervisão médica — **não** como diagnóstico autônomo.

| Uso adequado | Uso inadequado |
|--------------|----------------|
| Priorizar fila de pacientes para avaliação cardiológica | Substituir eletrocardiograma, exame físico ou protocolo hospitalar |
| Segunda opinião estatística em prontuário | Decisão terapêutica automática |
| Pesquisa operacional / protótipo FIAP | Implantação regulatória sem validação externa |

### Limitações
1. **Amostra limitada** (~900 registros únicos após limpeza) e origem em datasets mesclados (UCI).
2. **Viés de representatividade** (ex.: predominância masculina na EDA).
3. **Dados retrospectivos** — performance em produção pode ser menor.
4. **Calibração de threshold** depende do custo clínico local de FN vs FP.

### Riscos éticos e mitigação
| Risco | Mitigação |
|-------|-----------|
| Falso negativo | Threshold conservador (Recall alto), revisão médica obrigatória |
| Falso positivo | Confirmar com exames; evitar alarmismo automatizado |
| Viés algorítmico | Auditoria por subgrupos; diversificar base de treino |
| Opacidade | SHAP + feature importance para transparência |

### Por que o médico mantém a palavra final?

Medicina exige **contexto clínico integral** (sintomas, histórico, exames) que o modelo tabular não possui. A IA sugere **probabilidade de risco**; o profissional integra evidências, ética e responsabilidade legal pela decisão."""
    )
)

cells.append(md("## 8. Síntese executiva"))
cells.append(
    code(
        """save_metrics_table(test_df.reset_index(), METRICS_DIR / "final_test_metrics.csv")
print("Figuras em:", FIGURES_DIR)
print("Métricas:", METRICS_DIR / "final_test_metrics.csv")"""
    )
)
cells.append(
    md(
        """### Mensagem de encerramento

Desenvolvemos um pipeline reprodutível (limpeza → pré-processamento → Random Forest otimizado) com avaliação rigorosa em conjunto de **teste independente**, explicabilidade (importância + SHAP) e enquadramento ético como **ferramenta de apoio**.

**Recall no teste** e **contagem de falsos negativos** devem ser apresentados numericamente a partir das células acima após execução do notebook."""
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

out = ROOT / "notebooks" / "05_evaluation_explainability.ipynb"
out.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"OK: {out} ({len(cells)} celulas)")
