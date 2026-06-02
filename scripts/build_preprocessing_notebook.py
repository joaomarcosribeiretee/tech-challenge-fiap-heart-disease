# -*- coding: utf-8 -*-
"""Gera notebooks/02_preprocessing.ipynb com textos em UTF-8."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.preprocessing import (  # noqa: E402
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
)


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
        """# Pré-processamento de Dados — Risco Cardíaco

**Tech Challenge FIAP PosTech IA para Devs — Fase 1 (Etapa 3)**

Este notebook implementa **somente** a etapa de pré-processamento, preparando os dados para modelagem supervisionada posterior.

> **Aviso clínico:** transformações e limpezas são estatísticas. O sistema final será ferramenta de **apoio** à decisão médica — não substitui avaliação profissional.

**Decisões guiadas pela EDA (`01_eda.ipynb`):**
- `?` como ausência real em `ca`, `thal`, `slope`
- ~59% de duplicatas (remoção justificada)
- códigos heterogêneos pós-merge (`slope=3`, `ca=4`, `thal` em {0,6,7})
- target balanceado (~50/50)
- variáveis numéricas com escalas distintas → `StandardScaler` no Pipeline"""
    )
)

cells.append(md("## 1. Importações"))
cells.append(
    code(
        """import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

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

from src.preprocessing import (
    CATEGORICAL_FEATURES,
    DOMAIN_RULES,
    NUMERIC_FEATURES,
    PHYSICAL_BOUNDS,
    RANDOM_STATE,
    TARGET_COLUMN,
    build_preprocessor,
    clean_data,
    correlation_with_target,
    load_data,
    save_processed_data,
    split_data,
)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.figsize"] = (10, 5)
np.random.seed(RANDOM_STATE)

DATA_RAW = PROJECT_ROOT / "data" / "raw" / "raw_merged_heart_dataset.csv"
DATA_CLEAN = PROJECT_ROOT / "data" / "processed" / "heart_cleaned.csv"

print(f"Projeto: {PROJECT_ROOT}")
print(f"Dados brutos: {DATA_RAW}")"""
    )
)

cells.append(md("## 2. Carregamento dos dados"))
cells.append(
    code(
        """df_raw = load_data(DATA_RAW)
df_raw.head()"""
    )
)

cells.append(md("## 3. Revisão rápida da qualidade dos dados"))
cells.append(
    code(
        """print("Dimensões:", df_raw.shape)
print("\\nTipos:")
print(df_raw.dtypes)

df_check = df_raw.replace("?", np.nan)
print("\\nAusentes (após tratar '?'):")
print(df_check.isnull().sum().sort_values(ascending=False))

print("\\nDuplicatas:", df_raw.duplicated().sum())
print(f"Proporção: {df_raw.duplicated().mean():.1%}")

print("\\nValores únicos por coluna:")
for col in df_raw.columns:
    print(f"  {col}: {df_raw[col].nunique()}")

df_raw.describe(include="all").T"""
    )
)

cells.append(
    md(
        """### Interpretação — qualidade inicial

| Achado (EDA) | Implicação para pré-processamento |
|--------------|-----------------------------------|
| `?` em `ca`, `thal`, `slope` | Converter para `NaN` antes de qualquer imputação |
| ~59% duplicatas | Remover duplicatas para evitar viés e superestimação |
| `trestbps`, `chol`, `thalach` como string | Conversão numérica obrigatória |
| Códigos fora do domínio (`slope=3`, `ca=4`, `thal` 0/6/7) | Marcar como inválidos (`NaN`) — abordagem conservadora |
| Target ~50/50 | `stratify=y` no split treino/validação/teste (70/15/15) |"""
    )
)

cells.append(md("## 4. Limpeza de dados"))
cells.append(
    code(
        """df_clean = clean_data(df_raw)
removed = len(df_raw) - len(df_clean)
print(f"Linhas antes: {len(df_raw):,}")
print(f"Linhas após limpeza (sem duplicatas): {len(df_clean):,}")
print(f"Removidas por duplicata: {removed:,}")

print("\\nAusentes após limpeza:")
print(df_clean.isnull().sum().sort_values(ascending=False))

print("\\nDomínios validados:", list(DOMAIN_RULES.keys()))
print("Limites físicos:", PHYSICAL_BOUNDS)

df_clean.head()"""
    )
)

cells.append(
    md(
        """### Interpretação — limpeza

1. **`?` → NaN:** preserva transparência; imputação ocorre **somente no Pipeline** ajustado no treino.
2. **Remoção de duplicatas:** reduz risco de memorização de registros repetidos e métricas infladas.
3. **Códigos inválidos → NaN:** `slope=3`, `ca=4`, `thal∈{0,6,7}` refletem merge de bases com esquemas distintos; não forçamos recodificação arbitrária.
4. **Valores fisicamente implausíveis → NaN:** evita propagar erros de digitação para o modelo.
5. **Target preservado:** linhas sem `target` são descartadas (não há rotulo para supervisionar)."""
    )
)

cells.append(md("## 5. Separação entre features e target"))
cells.append(
    code(
        """X = df_clean.drop(columns=[TARGET_COLUMN])
y = df_clean[TARGET_COLUMN]

print("X shape:", X.shape)
print("y shape:", y.shape)
print("\\nDistribuição do target (%):")
print((y.value_counts(normalize=True) * 100).round(2))"""
    )
)

cells.append(md("## 6. Separação treino, validação e teste (70/15/15)"))
cells.append(
    code(
        """splits = split_data(
    df_clean,
    target_column=TARGET_COLUMN,
    test_size=0.15,
    val_size=0.15,
)

X_train = splits["X_train"]
X_val = splits["X_val"]
X_test = splits["X_test"]
y_train = splits["y_train"]
y_val = splits["y_val"]
y_test = splits["y_test"]

n = len(df_clean)
print(f"Total: {n}")
print(f"Treino:    {len(X_train):4d} ({len(X_train)/n:.1%})")
print(f"Validação: {len(X_val):4d} ({len(X_val)/n:.1%})")
print(f"Teste:     {len(X_test):4d} ({len(X_test)/n:.1%})")

for name, y_part in [("treino", y_train), ("validação", y_val), ("teste", y_test)]:
    print(f"\\nTarget — {name}:")
    print(y_part.value_counts(normalize=True).round(3))"""
    )
)

cells.append(
    md(
        """### Interpretação — split estratificado (70% / 15% / 15%)

| Conjunto | Papel |
|----------|--------|
| **Treino (70%)** | `fit` do Pipeline (pré-processamento + modelos na etapa seguinte) |
| **Validação (15%)** | Comparar Logistic Regression, Random Forest e KNN; escolher o melhor |
| **Teste (15%)** | Avaliação final **uma vez**, sem influenciar a escolha do modelo |

- **`stratify=y`:** mantém ~50/50 de classes em cada partição (coerente com a EDA).
- **Anti-leakage:** split definido **antes** de imputação, escala e OneHot; validação e teste só recebem `transform`."""
    )
)

cells.append(md("## 7. Identificação de variáveis"))
cells.append(
    code(
        """print("Numéricas contínuas:", NUMERIC_FEATURES)
print("Categóricas/discretas:", CATEGORICAL_FEATURES)
print("Target:", TARGET_COLUMN)

print("\\nExemplo de tipos após limpeza:")
print(X_train.dtypes)"""
    )
)

cells.append(
    md(
        """Embora `sex`, `cp`, `slope` etc. estejam armazenadas como números, representam **categorias clínicas codificadas**, não grandezas contínuas com intervalo proporcional.

Por isso:
- **Numéricas contínuas** → mediana + `StandardScaler`
- **Categóricas** → moda + `OneHotEncoder` (evita ordem artificial, ex.: `cp=3` não é "3× maior" que `cp=0`)"""
    )
)

cells.append(md("## 8. Pipeline de pré-processamento"))
cells.append(
    code(
        """preprocessor = build_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)
preprocessor"""
    )
)

cells.append(
    code(
        """# Ajuste SOMENTE no treino — evita data leakage
preprocessor.fit(X_train)

X_train_transformed = preprocessor.transform(X_train)
X_val_transformed = preprocessor.transform(X_val)
X_test_transformed = preprocessor.transform(X_test)

print("Shape treino transformado:", X_train_transformed.shape)
print("Shape validação transformada:", X_val_transformed.shape)
print("Shape teste transformado:", X_test_transformed.shape)

# Estatísticas da escala (aprendidas no treino)
num_pipe = preprocessor.named_transformers_["num"]
scaler = num_pipe.named_steps["scaler"]
print("\\nMédias aprendidas (numéricas):", scaler.mean_.round(2))
print("Desvios aprendidos (numéricas):", scaler.scale_.round(2))"""
    )
)

cells.append(
    md(
        """### Interpretação — Pipeline e vazamento de dados

| Etapa | Onde é aprendida | Por quê |
|-------|------------------|---------|
| Mediana / moda de imputação | Treino | Estatísticas do mundo real vêm só do treino |
| Média e desvio do `StandardScaler` | Treino | Evita usar informação de validação/teste |
| Categorias do `OneHotEncoder` | Treino | Validação e teste só recebem transformação |

Validação e teste são **apenas transformados** (`transform`), nunca ajustados (`fit`). Na modelagem, `fit` do classificador também ocorre só no treino; validação serve para comparar modelos."""
    )
)

cells.append(md("## 9. Análise de correlação"))
cells.append(md("### 9.1 Correlação no dataset limpo (antes do split)"))
cells.append(
    code(
        """df_corr = df_clean.copy()
cols_corr = NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET_COLUMN]
for col in cols_corr:
    df_corr[col] = pd.to_numeric(df_corr[col], errors="coerce")

corr_matrix = df_corr[cols_corr].corr(method="pearson")

plt.figure(figsize=(12, 10))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(
    corr_matrix,
    mask=mask,
    annot=True,
    fmt=".2f",
    cmap="RdBu_r",
    center=0,
    linewidths=0.5,
    square=True,
)
plt.title("Correlação (Pearson) — dataset limpo")
plt.tight_layout()
plt.show()"""
    )
)

cells.append(md("### 9.2 Correlação focada no target"))
cells.append(
    code(
        """corr_target = correlation_with_target(df_clean)
print("Correlação com target (|r| decrescente):")
print(corr_target)

plt.figure(figsize=(8, 6))
colors = ["#d62828" if v > 0 else "#1d3557" for v in corr_target]
sns.barplot(x=corr_target.values, y=corr_target.index, palette=colors, hue=corr_target.index, legend=False)
plt.axvline(0, color="black", linewidth=0.8)
plt.title("Correlação de Pearson com target")
plt.xlabel("Coeficiente r")
plt.ylabel("Variável")
plt.tight_layout()
plt.show()"""
    )
)

cells.append(
    md(
        """### Interpretação — correlação (sem causalidade)

- **`slope` e `cp`** tendem a apresentar as maiores magnitudes com `target` — coerente com a EDA.
- **`thalach`, `oldpeak`, `exang`, `ca`** também mostram associação moderada/fraca.
- **`fbs` e `chol`** costumam ser mais fracos isoladamente — podem ganhar relevância em modelo multivariado.
- Correlação mede **relação linear**; categorias codificadas numericamente podem subestimar/sobreestimar relações — reforça o uso de `OneHotEncoder` no Pipeline.
- **Não implica causalidade clínica**; confirmação virá na modelagem (Recall, matriz de confusão, SHAP)."""
    )
)

cells.append(md("## 10. Salvar dados processados"))
cells.append(
    code(
        """saved_path = save_processed_data(df_clean, DATA_CLEAN)
print(f"Dataset limpo salvo em: {saved_path}")
print("Nota: escala e one-hot ficam no Pipeline (joblib futuro), não no CSV.")"""
    )
)

cells.append(md("## 11. Funções reutilizáveis (`src/preprocessing.py`)"))
cells.append(
    md(
        """O módulo `src/preprocessing.py` centraliza:

- `load_data(path)` — carga e rename `thalachh` → `thalach`
- `clean_data(df)` — limpeza conservadora
- `split_data(df, target_column)` — 70/15/15 estratificado (treino/validação/teste)
- `build_preprocessor(numeric_features, categorical_features)` — `ColumnTransformer`
- `save_processed_data(df, path)` — CSV limpo
- `correlation_with_target(df)` — ranking de correlação

Na etapa de modelagem (`src/train.py`), o mesmo `preprocessor` será incorporado a um `Pipeline` final com o estimador."""
    )
)

cells.append(
    md(
        """## 12. Conclusões do pré-processamento

### Problemas encontrados
- Ausências mascaradas como `?` (principalmente `ca`, `thal`, `slope`)
- Alta taxa de duplicatas (~59%)
- Tipos mistos (strings em variáveis numéricas)
- Códigos fora do domínio clínico esperado após merge de bases

### Tratamentos aplicados
- Conversão de `?` para `NaN` e tipos numéricos
- Remoção de duplicatas
- Invalidação conservadora de códigos e valores implausíveis
- Imputação, escala e encoding **apenas via Pipeline ajustado no treino**

### Variáveis numéricas (contínuas)
`age`, `trestbps`, `chol`, `thalach`, `oldpeak`

### Variáveis categóricas (codificadas)
`sex`, `cp`, `fbs`, `restecg`, `exang`, `slope`, `ca`, `thal`

### Como o pipeline evita vazamento
Todas as estatísticas (mediana, moda, média, desvio, categorias one-hot) são aprendidas **exclusivamente em `X_train`**. Validação e teste recebem somente `transform`.

### Dataset pronto para modelagem?
**Sim.** Temos split 70/15/15 estratificado (treino/validação/teste), pipeline reprodutível e CSV limpo em `data/processed/heart_cleaned.csv`, pronto para modelagem supervisionada com foco em **Recall** em contexto médico."""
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
        "language_info": {
            "name": "python",
            "pygments_lexer": "ipython3",
        },
    },
    "cells": cells,
}

out_path = ROOT / "notebooks" / "02_preprocessing.ipynb"
out_path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"OK: {out_path} ({len(cells)} celulas)")
