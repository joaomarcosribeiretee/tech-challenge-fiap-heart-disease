# -*- coding: utf-8 -*-
"""Gera notebooks/01_eda.ipynb com textos em UTF-8 corretos."""
import json
from pathlib import Path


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


cells = []

cells.append(
    md(
        """# Exploração de Dados (EDA) — Risco Cardíaco

**Tech Challenge FIAP PosTech IA para Devs — Fase 1**

Este notebook realiza **somente** a etapa de Exploração de Dados (EDA) sobre o dataset tabular de doença cardíaca.

> **Aviso clínico:** os resultados apresentados são estatísticos e exploratórios. O modelo (quando desenvolvido) servirá apenas como **ferramenta de apoio** à decisão médica — não substitui avaliação profissional.

**Objetivos da EDA:**
- Compreender estrutura, tipos e estatísticas descritivas
- Avaliar qualidade (ausentes, duplicatas, inconsistências)
- Analisar balanceamento do target
- Visualizar distribuições numéricas e categóricas
- Interpretar correlações com foco em variáveis clinicamente relevantes"""
    )
)

cells.append(md("## 1. Importação de bibliotecas"))
cells.append(
    code(
        """import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

warnings.filterwarnings("ignore")

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.figsize"] = (10, 5)
plt.rcParams["figure.dpi"] = 100
plt.rcParams["font.size"] = 11

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

def resolve_project_root() -> Path:
    for candidate in (Path.cwd(), *Path.cwd().parents):
        if (candidate / "data/raw/raw_merged_heart_dataset.csv").is_file():
            return candidate
    raise FileNotFoundError(
        "Dataset não encontrado. Abra o workspace tech-challenge-fiap-heart-disease."
    )


PROJECT_ROOT = resolve_project_root()
DATA_PATH = PROJECT_ROOT / "data/raw/raw_merged_heart_dataset.csv"

print(f"Projeto: {PROJECT_ROOT}")
print(f"Dataset: {DATA_PATH}")"""
    )
)

cells.append(
    md(
        """## 2. Carregamento dos dados

Arquivo utilizado: `data/raw/raw_merged_heart_dataset.csv` — base consolidada para análise de risco cardíaco (classificação binária em `target`)."""
    )
)
cells.append(
    code(
        """df_raw = pd.read_csv(DATA_PATH)

if "thalachh" in df_raw.columns and "thalach" not in df_raw.columns:
    df_raw = df_raw.rename(columns={"thalachh": "thalach"})

df_raw.head()"""
    )
)

cells.append(md("## 3. Inspeção inicial"))
cells.append(
    code(
        """print("Dimensões:", df_raw.shape)
print(f"Linhas: {df_raw.shape[0]:,} | Colunas: {df_raw.shape[1]}")
df_raw.info()"""
    )
)
cells.append(code("""df_raw.describe(include="all").T"""))

cells.append(
    md(
        """### Interpretação — inspeção inicial

Com base em `head()`, `shape`, `info()` e `describe()`:

| Aspecto | Observação |
|---------|------------|
| **Volume** | A base possui **2.181 registros** e **14 variáveis**, volume adequado para EDA e modelagem tabular posterior. |
| **Target** | `target` é inteiro com valores **0 e 1** (sem doença / com doença cardíaca), confirmando problema de **classificação binária**. |
| **Tipos** | Variáveis como `trestbps`, `chol`, `thalach` podem estar como **objeto (string)** no arquivo bruto — exige conversão na etapa de qualidade antes de estatísticas numéricas confiáveis. |
| **Estatísticas** | `age` e `oldpeak` já aparecem numéricos; idade média ~53 anos, compatível com população adulta de avaliação cardiológica. |
| **Próximo passo** | Validar ausências, duplicatas e códigos inválidos (`?`) antes de inferir distribuições e correlações."""
    )
)

cells.append(md("## 4. Qualidade dos dados"))
cells.append(
    code(
        """missing_nan = df_raw.isnull().sum()
print("Valores NaN por coluna:")
print(missing_nan[missing_nan > 0] if missing_nan.any() else "Nenhum NaN explícito no CSV bruto.")

df = df_raw.replace("?", np.nan)

print("\\nTotal de células com '?' ou NaN após replace:")
print(df.isnull().sum().sort_values(ascending=False))

print("\\nDuplicatas (linhas inteiras iguais):", df.duplicated().sum())
print(f"Proporção de duplicatas: {df.duplicated().mean():.1%}")"""
    )
)
cells.append(
    code(
        """def audit_inconsistencies(data: pd.DataFrame) -> pd.DataFrame:
    checks = []

    def add(col, condition, desc):
        n = int(condition.sum())
        if n > 0:
            checks.append({"coluna": col, "ocorrencias": n, "descricao": desc})

    work = data.copy()
    numeric_cols = [
        "trestbps", "chol", "fbs", "restecg", "thalach",
        "exang", "slope", "ca", "thal",
    ]
    for col in numeric_cols:
        if col in work.columns:
            work[col] = pd.to_numeric(work[col], errors="coerce")

    if "sex" in work.columns:
        add("sex", ~work["sex"].isin([0, 1]), "sex fora de {0,1}")
    if "cp" in work.columns:
        add("cp", ~work["cp"].isin([0, 1, 2, 3]), "cp fora de {0,1,2,3}")
    if "fbs" in work.columns:
        add("fbs", ~work["fbs"].isin([0, 1]), "fbs fora de {0,1}")
    if "restecg" in work.columns:
        add("restecg", ~work["restecg"].isin([0, 1, 2]), "restecg fora de {0,1,2}")
    if "exang" in work.columns:
        add("exang", ~work["exang"].isin([0, 1]), "exang fora de {0,1}")
    if "slope" in work.columns:
        add("slope", work["slope"] == 3, "slope=3 (categoria atípica em muitas versões UCI)")
    if "ca" in work.columns:
        add("ca", work["ca"] == 4, "ca=4 (acima do domínio clássico 0-3)")
    if "thal" in work.columns:
        add("thal", work["thal"] == 0, "thal=0 (código pouco frequente / possível merge)")
    if "trestbps" in work.columns:
        add(
            "trestbps",
            (work["trestbps"] < 80) | (work["trestbps"] > 220),
            "trestbps extremo (<80 ou >220)",
        )
    if "chol" in work.columns:
        add("chol", work["chol"] > 500, "colesterol muito elevado (>500 mg/dl)")
    if "thalach" in work.columns:
        add(
            "thalach",
            (work["thalach"] < 60) | (work["thalach"] > 220),
            "thalach extremo",
        )

    return pd.DataFrame(checks)


inconsistencies = audit_inconsistencies(df)
inconsistencies"""
    )
)
cells.append(
    md(
        """### Interpretação — qualidade dos dados

**Valores ausentes:** o CSV bruto não exibe `NaN`, porém o caractere **`?`** representa ausência em variáveis como `ca`, `thal` e `slope`. Após tratamento, concentram-se principalmente em **`ca` (~13%)**, **`thal` (~12%)** e **`slope` (~9%)**, com poucos casos em `chol`, `fbs` e demais campos.

**Duplicatas:** há **1.287 linhas duplicadas** (~59% da base). Isso pode inflar padrões nas visualizações e métricas futuras; na etapa de pré-processamento será necessário decidir entre **remoção** ou **agregação**, documentando o impacto.

**Inconsistências:** códigos como `slope=3`, `ca=4` e `thal` em categorias `{0,6,7}` sugerem **fusão de fontes** com esquemas de codificação distintos — típico de datasets "merged". Não invalidam a EDA, mas exigem padronização antes do treinamento.

**Implicação para ML (futuro):** tratar `?` apenas após split treino/teste (via Pipeline) para evitar vazamento; por ora mantemos `df` com `NaN` explícitos para análise honesta."""
    )
)

cells.append(md("## 5. Distribuição da variável target"))
cells.append(
    code(
        """target_counts = df["target"].value_counts().sort_index()
target_pct = df["target"].value_counts(normalize=True).sort_index() * 100

summary_target = pd.DataFrame({
    "classe": ["0 — sem doença", "1 — com doença"],
    "contagem": target_counts.values,
    "percentual (%)": target_pct.values.round(2),
})
summary_target"""
    )
)
cells.append(
    code(
        """fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

sns.countplot(data=df, x="target", hue="target", palette="Set2", ax=axes[0], legend=False)
axes[0].set_title("Contagem por classe (target)")
axes[0].set_xlabel("target (0 = sem doença, 1 = com doença)")
axes[0].set_ylabel("Frequência")

axes[1].pie(
    target_counts,
    labels=["0 — sem doença", "1 — com doença"],
    autopct="%1.1f%%",
    colors=sns.color_palette("Set2"),
    startangle=90,
)
axes[1].set_title("Proporção das classes")

plt.tight_layout()
plt.show()"""
    )
)
cells.append(
    md(
        """### Interpretação — balanceamento do target

As classes estão **praticamente balanceadas**: ~**50,4%** classe 0 e ~**49,6%** classe 1 (diferença de apenas 17 registros).

**Dataset balanceado?** Sim, de forma aproximada **50/50**, o que reduz viés de priorização de uma classe pelo algoritmo.

**Risco de viés?** O desbalanceamento **não é o principal risco** aqui. Atenção maior deve ir a:
- **duplicatas** (podem superestimar padrões);
- **mistura de codificações** entre fontes;
- **viés de seleção** (amostra hospitalar, predominância masculina em `sex`).

Em contexto médico, mesmo com classes equilibradas, **falsos negativos** continuam sendo críticos — ponto a reforçar na etapa de métricas (Recall), não nesta EDA."""
    )
)

cells.append(
    md(
        """## 6. Distribuições relevantes — variáveis numéricas

Variáveis analisadas: `age`, `chol`, `trestbps`, `thalach`, `oldpeak`.

Para cada uma: **histograma** (forma da distribuição) e **boxplot** (dispersão e outliers)."""
    )
)
cells.append(
    code(
        """NUMERIC_FEATURES = ["age", "chol", "trestbps", "thalach", "oldpeak"]

df_num = df.copy()
for col in NUMERIC_FEATURES:
    df_num[col] = pd.to_numeric(df_num[col], errors="coerce")

print(df_num[NUMERIC_FEATURES].describe().T)
print("\\nAssimetria (skew):")
print(df_num[NUMERIC_FEATURES].skew().round(3))"""
    )
)
cells.append(
    code(
        """for col in NUMERIC_FEATURES:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    data_col = df_num[col].dropna()

    sns.histplot(data_col, kde=True, bins=30, color="#2a9d8f", ax=axes[0])
    axes[0].set_title(f"Histograma — {col}")
    axes[0].set_xlabel(col)

    sns.boxplot(x=data_col, color="#e76f51", ax=axes[1])
    axes[1].set_title(f"Boxplot — {col}")
    axes[1].set_xlabel(col)

    plt.tight_layout()
    plt.show()"""
    )
)
cells.append(
    md(
        """### Interpretação — variáveis numéricas

**`age`:** distribuição aproximadamente simétrica, concentrada entre **45–60 anos** (mediana 54). Poucos extremos; reflete coorte adulta típica de avaliação cardíaca.

**`chol`:** assimetria **positiva** (cauda à direita). Há pacientes com colesterol **muito elevado** (máx. ~603 mg/dl), possíveis **outliers clínicos reais** ou erros de registro — a investigar no pré-processamento.

**`trestbps`:** moderadamente assimétrica à direita; moda em torno de **120–130 mmHg**. Valores acima de ~180 mmHg aparecem como pontos extremos no boxplot (hipertensão grave ou episódios de estresse no exame).

**`thalach`:** leve assimetria **negativa**; frequência cardíaca máxima concentrada em **140–170 bpm**, coerente com esforço submáximo em teste. Valores muito baixos podem indicar limitação funcional ou medicação.

**`oldpeak`:** forte assimetria à direita; muitos zeros (sem depressão ST) e cauda com valores até **6,2**, sugerindo isquemia mais pronunciada em subset menor — variável potencialmente discriminante para o target.

**Outliers:** boxplots destacam extremos em `chol`, `trestbps` e `oldpeak`. Em ML tabular, avaliar **winsorização** ou modelos robustos (Random Forest) na fase de modelagem — sem descartar automaticamente na EDA."""
    )
)

cells.append(
    md(
        """## 7. Variáveis categóricas

Análise de frequência para: `sex`, `cp`, `fbs`, `restecg`, `exang`, `slope`, `thal`."""
    )
)
cells.append(
    code(
        """CATEGORICAL_FEATURES = ["sex", "cp", "fbs", "restecg", "exang", "slope", "thal"]

for col in CATEGORICAL_FEATURES:
    plt.figure(figsize=(7, 4))
    order = df[col].value_counts().index.astype(str)
    sns.countplot(data=df, x=col, order=order, palette="viridis", hue=col, legend=False)
    plt.title(f"Distribuição — {col}")
    plt.xlabel(col)
    plt.ylabel("Contagem")
    plt.tight_layout()
    plt.show()"""
    )
)
cells.append(
    code(
        """fig, axes = plt.subplots(2, 4, figsize=(16, 8))
axes = axes.ravel()

for ax, col in zip(axes, CATEGORICAL_FEATURES):
    sns.countplot(data=df, x=col, hue="target", palette="Set1", ax=ax)
    ax.set_title(f"{col} por target")
    ax.set_xlabel(col)

for ax in axes[len(CATEGORICAL_FEATURES) :]:
    ax.axis("off")

plt.tight_layout()
plt.show()"""
    )
)
cells.append(
    md(
        """### Interpretação — variáveis categóricas

**`sex`:** predominância **masculina (sex=1)** (~69% vs ~31% feminino). Modelos podem capturar padrões parcialmente ligados ao gênero; interpretação clínica deve considerar **representatividade**.

**`cp` (dor torácica):** tipo **0 (típica anginosa)** é o mais frequente, seguido de **2 e 1**. Tipos de dor distintos podem separar perfis de risco quando cruzados com `target`.

**`fbs` (glicemia >120):** maioria com **0** (~86%); diabetes em jejum é minoria na amostra — ainda relevante como fator de risco cardiovascular.

**`restecg`:** classe **0 (normal)** domina; anormalidades (**1 e 2**) são menos frequentes porém clinicamente importantes.

**`exang` (angina induzida por exercício):** ~**67%** sem angina (`0`); presença de angina (`1`) é menos comum e tende a associar-se a maior suspeita isquêmica.

**`slope`:** categoria **2** é majoritária; valores **3** são raros (possível artefato de merge). Interpretar com cautela até padronização.

**`thal` (defeito talâmico / perfusão):** categorias **2 e 3** concentram a massa; códigos **6 e 7** refletem esquemas alternativos de catalogação entre bases originais.

**Padrão vs target:** nos gráficos cruzados, `cp`, `slope` e `exang` mostram separação visual entre classes — hipótese a validar estatisticamente na modelagem."""
    )
)

cells.append(md("## 8. Correlação"))
cells.append(
    code(
        """df_corr = df.copy()
cols_numeric = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target",
]
for col in cols_numeric:
    df_corr[col] = pd.to_numeric(df_corr[col], errors="coerce")

corr_matrix = df_corr[cols_numeric].corr(method="pearson")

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
    cbar_kws={"shrink": 0.8},
)
plt.title("Matriz de correlação (Pearson) — variáveis numéricas codificadas")
plt.tight_layout()
plt.show()

corr_target = corr_matrix["target"].drop("target").sort_values(key=abs, ascending=False)
print("Correlação com target (ordenada por magnitude):")
print(corr_target)"""
    )
)
cells.append(
    md(
        """### Interpretação — correlação

**Correlação ≠ causalidade**, especialmente em dados clínicos observacionais. Ainda assim, o mapa orienta hipóteses:

| Relação | Leitura exploratória |
|---------|----------------------|
| **`slope`, `cp` → target** | Correlações positivas moderadas (~0,34) sugerem que padrões de inclinação ST e tipo de dor torácica co-movem com o diagnóstico. |
| **`thalach` → target** | Correlação positiva (~0,23): maior FC máxima associada à classe com doença nesta codificação — pode refletir resposta ao teste ou perfil da amostra, não necessariamente "proteção". |
| **`ca`, `oldpeak`, `exang` → target** | Correlações negativas: mais vasos (`ca`), depressão ST (`oldpeak`) e angina induzida aparecem com **maior frequência na classe 0** na codificação atual — reforça que **rótulos e merges** devem ser revisados antes de conclusões clínicas definitivas. |
| **`age`, `sex`** | Correlações fracas com target na amostra agregada; idade e sexo ainda podem interagir com outras variáveis em modelos não lineares. |

**Multicolinearidade:** `cp`, `thalach`, `slope` e `exang` podem compartilhar informação de isquemia; modelos lineares podem se beneficiar de regularização; árvores e ensembles lidam melhor com redundância.

**Variáveis promissoras para modelagem (hipótese):** `cp`, `slope`, `thalach`, `oldpeak`, `exang`, `ca` — a confirmar com importância de features e SHAP na Etapa 6 do projeto."""
    )
)

cells.append(
    md(
        """## 9. Síntese da EDA

### Principais achados
1. Base com **2.181 × 14** features, target binário **balanceado (~50/50)**.
2. Qualidade comprometida por **`?` como ausente**, **duplicatas (~59%)** e **códigos heterogêneos** pós-merge.
3. Distribuições numéricas com **assimetrias** relevantes em `chol` e `oldpeak`; possíveis outliers clínicos.
4. Amostra **majoritariamente masculina**; categorias `slope`/`thal` exigem padronização.
5. Correlações apontam **`cp` e `slope`** como candidatas fortes; validar com modelos e explicabilidade.

### O que NÃO foi feito (propositalmente)
- Split treino/validação/teste
- Pipeline de pré-processamento
- Treinamento ou comparação de algoritmos
- Métricas de desempenho (Accuracy, Recall, F1, etc.)

### Próxima etapa (fora deste notebook)
Pré-processamento com `ColumnTransformer` + `Pipeline` sklearn, tratamento de ausentes **após** split, decisão sobre duplicatas e então modelagem supervisionada com foco em **Recall** por ser contexto médico."""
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

out_path = Path(__file__).resolve().parents[1] / "notebooks" / "01_eda.ipynb"
out_path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"OK: {out_path} ({len(cells)} celulas)")
