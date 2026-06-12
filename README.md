# Predição de Risco Cardíaco — Tech Challenge Fase 1

> **FIAP PosTech — IA para Devs**
> Pós-Graduação em Inteligência Artificial para Desenvolvedores

**Aluno:** João Marcos Ribeirete Garbelini
**Fase:** 1 — Aprendizado de Máquina Supervisionado

---

## Links de entrega

| Recurso | URL |
|---------|-----|
| **Repositório Git** | https://github.com/joaomarcosribeiretee/tech-challenge-fiap-heart-disease |
| **Vídeo de apresentação** (YouTube — não listado) | https://www.youtube.com/watch?v=rHZVZQ1QG5Q |
| **Dataset** (Kaggle) | https://www.kaggle.com/datasets/atousaomidvar/raw-merged-heart-dataset |
| **Relatório técnico** | [`reports/technical_report.md`](reports/technical_report.md) |

> O **PDF** da entrega FIAP é gerado a partir do relatório técnico + figuras em `reports/figures/` e enviado na plataforma da pós.

---

## Sumário

1. [Contexto e Problema de Negócio](#1-contexto-e-problema-de-negócio)
2. [Objetivo](#2-objetivo)
3. [Dataset](#3-dataset)
4. [Metodologia](#4-metodologia)
5. [Estrutura do Repositório](#5-estrutura-do-repositório)
6. [Resultados](#6-resultados)
7. [Explicabilidade](#7-explicabilidade)
8. [Como Executar](#8-como-executar)
9. [Dependências](#9-dependências)
10. [Limitações e Considerações Éticas](#10-limitações-e-considerações-éticas)

---

## 1. Contexto e Problema de Negócio

Doenças cardiovasculares representam a principal causa de morte no mundo, segundo a Organização Mundial da Saúde. A identificação precoce de pacientes em risco é um dos maiores desafios da medicina preventiva: exames especializados têm custo elevado, a demanda supera a oferta de cardiologistas e triagens tardias resultam em intervenções de emergência evitáveis.

Este projeto propõe um **sistema de apoio à decisão médica** baseado em Machine Learning supervisionado. A partir de dados clínicos tabulares coletados em consulta (pressão arterial, eletrocardiograma, teste de esforço, colesterol, entre outros), o modelo classifica o paciente como **baixo risco (0)** ou **alto risco (1)** de doença cardíaca, fornecendo ao profissional de saúde uma probabilidade calibrada para orientar a priorização de investigação.

> **Aviso clínico:** este sistema é uma **ferramenta de apoio à triagem**. O médico sempre tem a palavra final no diagnóstico e na conduta terapêutica. A IA não substitui avaliação profissional, exame físico ou protocolo hospitalar.

---

## 2. Objetivo

Desenvolver, treinar, avaliar e interpretar um pipeline completo de classificação binária supervisionada para predição de risco cardíaco, seguindo o fluxo obrigatório do Tech Challenge:

| Etapa | Descrição |
|-------|-----------|
| 1. Dataset | Carregamento, inspeção e compreensão dos dados brutos |
| 2. EDA | Análise exploratória com estatísticas descritivas e visualizações |
| 3. Pré-processamento | Limpeza, imputação, encoding e escala sem vazamento de dados |
| 4. Correlação | Análise de associação entre features e target |
| 5. Treino | Comparação de 4 classificadores com mesmo pipeline |
| 6. Avaliação | Métricas no conjunto de teste independente |
| 7. Explicabilidade | Feature Importance e SHAP |
| 8. Discussão crítica | Limitações, riscos éticos e uso adequado |

**Métricas prioritárias:** Recall (foco em reduzir falsos negativos), F1-Score, ROC-AUC, Accuracy e Precision.

---

## 3. Dataset

### Fonte

Dataset **Raw Merged Heart Dataset** — merge das bases públicas do **UCI Machine Learning Repository** (Cleveland, Hungarian, Switzerland, VA Long Beach), publicado no Kaggle por [atousaomidvar](https://www.kaggle.com/datasets/atousaomidvar/raw-merged-heart-dataset).

| Recurso | Link / caminho |
|---------|----------------|
| **Download (Kaggle)** | https://www.kaggle.com/datasets/atousaomidvar/raw-merged-heart-dataset |
| UCI (fonte original) | https://archive.ics.uci.edu/ml/datasets/heart+disease |
| Arquivo local esperado | `data/raw/raw_merged_heart_dataset.csv` |

> O CSV **não é versionado no Git** (`.gitignore`). Após clonar o repositório, baixe o dataset no Kaggle e salve em `data/raw/raw_merged_heart_dataset.csv` (renomeie se o arquivo baixado tiver outro nome).

### Características

| Atributo | Valor |
|----------|-------|
| Linhas (bruto) | 2.181 |
| Linhas (após limpeza) | 894 |
| Colunas | 14 (13 features + 1 target) |
| Target | Binário: 0 = sem doença / 1 = com doença |
| Balanceamento | ~50% / 50% (bem balanceado) |

### Features

**Variáveis numéricas contínuas:**

| Feature | Descrição clínica |
|---------|-------------------|
| `age` | Idade do paciente (anos) |
| `trestbps` | Pressão arterial em repouso (mmHg) |
| `chol` | Colesterol sérico (mg/dl) |
| `thalach` | Frequência cardíaca máxima atingida (bpm) |
| `oldpeak` | Depressão do segmento ST induzida por exercício |

**Variáveis categóricas codificadas:**

| Feature | Descrição clínica |
|---------|-------------------|
| `sex` | Sexo: 0 = feminino, 1 = masculino |
| `cp` | Tipo de dor torácica: 0–3 |
| `fbs` | Glicemia em jejum > 120 mg/dl: 0 = não, 1 = sim |
| `restecg` | Resultado do ECG em repouso: 0–2 |
| `exang` | Angina induzida por exercício: 0 = não, 1 = sim |
| `slope` | Inclinação do segmento ST no pico do exercício: 0–2 |
| `ca` | Número de vasos principais (0–3) coloridos por fluoroscopia |
| `thal` | Defeito de perfusão miocárdica: 1–3 |

### Qualidade dos dados (descobertas da EDA)

- **59% de duplicatas** no dataset bruto (1.287 linhas repetidas) — removidas antes do split
- Valores ausentes mascarados como `"?"` nas colunas `ca`, `thal` e `slope`
- Tipos heterogêneos: colunas numéricas armazenadas como string no CSV bruto
- Códigos fora do domínio esperado (`slope=3`, `ca=4`, `thal∈{0,6,7}`) — artefatos do merge de bases com esquemas distintos

---

## 4. Metodologia

### 4.1 Pré-processamento

- Substituição de `"?"` por `NaN`
- Remoção de duplicatas (2.181 → 894 registros)
- Invalidação de códigos fora do domínio clínico
- Invalidação de valores fisicamente implausíveis (limites configurados em `src/preprocessing.py`)
- Split estratificado **70% treino / 15% validação / 15% teste** com `random_state=42`

**Pipeline sklearn (sem data leakage):**

```
ColumnTransformer
├── Numéricas: SimpleImputer(median) → StandardScaler
└── Categóricas: SimpleImputer(most_frequent) → OneHotEncoder(handle_unknown='ignore')
```

Todas as estatísticas (mediana, moda, média, desvio padrão, categorias) são aprendidas **exclusivamente no conjunto de treino**. Validação e teste recebem apenas `transform`.

### 4.2 Modelos Comparados

Quatro classificadores treinados com o mesmo pipeline de pré-processamento:

| Modelo | Biblioteca |
|--------|-----------|
| Regressão Logística | `sklearn.linear_model.LogisticRegression` |
| Random Forest | `sklearn.ensemble.RandomForestClassifier` |
| K-Nearest Neighbors | `sklearn.neighbors.KNeighborsClassifier` |
| XGBoost | `xgboost.XGBClassifier` |

### 4.3 Seleção e Otimização do Modelo

O **Random Forest** foi selecionado manualmente após análise das métricas na validação (melhor F1 e ROC-AUC). A otimização de hiperparâmetros utilizou `RandomizedSearchCV` (n_iter=20, cv=5, scoring="recall") exclusivamente sobre o conjunto de treino — `scoring="recall"` alinha a busca de hiperparâmetros com o objetivo clínico declarado: minimizar falsos negativos.

**Espaço de busca:**

```python
{
    "n_estimators":      [100, 200, 300],
    "max_depth":         [5, 8, 10, 12, 15],
    "min_samples_split": [2, 5, 10, 15],
    "min_samples_leaf":  [2, 4, 8, 12],
    "max_features":      ["sqrt", "log2"],
    "criterion":         ["gini", "entropy"],
    "class_weight":      [None, "balanced"],
}
```

**Melhor combinação (CV recall = 0,7661):** `max_depth=15`, `min_samples_leaf=12`, `criterion=entropy`, `class_weight=balanced`, `n_estimators=100`, `max_features=sqrt`.

### 4.4 Ajuste de Threshold

O threshold padrão (0.5) foi substituído por **0.35**, selecionado por análise da curva Precision-Recall e `threshold_sweep` na validação, priorizando Recall (redução de falsos negativos). Em triagem cardíaca, liberar um paciente com risco real (falso negativo) é mais grave do que encaminhar um paciente saudável para investigação adicional (falso positivo). A análise de custo paramétrica (C_FN=10×C_FP) confirma que thresholds entre 0.30–0.40 minimizam o custo esperado, com 0.35 como ponto ótimo observado.

---

## 5. Estrutura do Repositório

```
tech-challenge-fiap-heart-disease/
│
├── data/                                      # CSVs locais (não versionados — ver Kaggle)
│   ├── raw/raw_merged_heart_dataset.csv
│   └── processed/heart_cleaned.csv
│
├── models/
│   └── best_model.joblib                      # Pipeline final (versionado no Git)
│
├── notebooks/
│   ├── 01_data_exploration.ipynb              # EDA completa
│   ├── 02_data_preprocessing.ipynb            # Pré-processamento e correlação
│   ├── 03_modeling.ipynb                      # Comparação dos 4 classificadores
│   ├── 04a_model_training_tuning.ipynb        # Otimização do Random Forest
│   └── 04b_model_evaluation_explainability.ipynb  # Avaliação final + SHAP
│
├── reports/
│   ├── technical_report.md                    # Relatório técnico (base do PDF de entrega)
│   ├── figures/                               # Gráficos (versionados — gerados pelos notebooks)
│   └── metrics/                               # CSVs de métricas finais
│
├── app/
│   └── streamlit_app.py                       # Demo interativa (apoio à triagem)
│
├── tests/
│   └── test_preprocessing.py                  # Testes do pipeline de limpeza
│
├── scripts/
│   ├── run_all_notebooks.ps1                  # Executa todos os notebooks em sequência
│   ├── start_jupyter.ps1                      # Inicializa o Jupyter Lab
│   └── reset_jupyter.ps1                      # Reinicia o servidor Jupyter
│
├── src/
│   ├── __init__.py
│   ├── paths.py                               # Resolução de caminhos do projeto
│   ├── preprocessing.py                       # Limpeza, split e pipeline de pré-proc
│   ├── train.py                               # Treino e comparação dos modelos
│   ├── evaluate.py                            # Métricas, matrizes e curvas ROC
│   ├── tuning.py                              # Busca de hiperparâmetros e threshold sweep
│   ├── explainability.py                      # Feature Importance e SHAP
│   └── viz.py                                 # Visualizações comparativas
│
├── Dockerfile                                 # Container da demo Streamlit
├── requirements.txt                           # Dependências fixadas
└── README.md                                  # Este arquivo
```

---

## 6. Resultados

### 6.1 Comparação de modelos — validação (threshold = 0.5)

| Modelo | Accuracy | Precision | Recall | F1 | ROC-AUC |
|--------|----------|-----------|--------|-----|---------|
| **Random Forest** | **0.8134** | **0.7931** | 0.7797 | **0.7863** | **0.8859** |
| XGBoost | 0.8060 | 0.7895 | 0.7627 | 0.7759 | 0.8762 |
| Logistic Regression | 0.7612 | 0.7213 | 0.7458 | 0.7333 | 0.8371 |
| KNN | 0.7090 | 0.6786 | 0.6441 | 0.6609 | 0.8076 |

**Modelo selecionado:** Random Forest — melhor F1 e ROC-AUC na validação.

### 6.2 Impacto da otimização — validação

| Configuração | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| RF Baseline | 0.50 | 0.8134 | 0.7931 | 0.7797 | 0.7863 | 0.8859 |
| **RF Otimizado** | **0.35** | 0.7687 | 0.6707 | **0.9322** | **0.7801** | **0.8768** |

### 6.3 Avaliação final — conjunto de teste (RF Otimizado, threshold = 0.35)

| Métrica | Valor |
|---------|-------|
| **Accuracy** | 0.7407 |
| **Precision** | 0.6471 |
| **Recall** | **0.9167** |
| **F1-Score** | 0.7586 |
| **ROC-AUC** | 0.8851 |

**Matriz de confusão (teste, thr=0.35):** TN=45 · FP=30 · FN=5 · TP=55

> Fonte canônica: `reports/metrics/final_test_metrics.csv` (gerado pelo notebook `04b`) e `src/tuning.py` (`CHOSEN_THRESHOLD=0.35`, `random_state=42`).

> **Interpretação do Recall:** o modelo identificou **91,7%** dos pacientes com risco cardíaco real no conjunto de teste — apenas **5 falsos negativos** em 60 casos de risco. IC 95% de Wilson: **[81,9%, 96,4%]**.

### 6.4 Justificativa do trade-off Precision × Recall

Com `scoring="recall"` na busca de hiperparâmetros e threshold = 0.35:

- **Recall subiu:** de ~0.78 (baseline) para **0.92** no teste — menos pacientes de risco escapam da triagem
- **Precision caiu:** de ~0.79 para **0.65** — mais exames de confirmação solicitados, clinicamente aceitável
- A busca com `scoring="recall"` e o threshold conservador (0.35) são as alavancas desta melhora

Em triagem cardíaca, este trade-off é clinicamente justificável: o custo de um falso negativo (evento cardíaco não tratado) supera largamente o custo de um falso positivo (exame adicional).

---

## 7. Explicabilidade

### 7.1 Feature Importance (Random Forest)

Importâncias agregadas por variável clínica (soma das colunas OHE, modelo final):

| Feature | Importância |
|---------|------------:|
| `cp` | 27,5% |
| `thal` | 18,0% |
| `slope` | 10,4% |
| `oldpeak` | 9,2% |
| `exang` | 7,1% |

- **`cp` (tipo de dor torácica)** — principal indicador; coerente com a EDA e a literatura
- **`thal` e `slope`** — forte associação com o target na exploração (Cramér's V)
- **`oldpeak` e `exang`** — marcadores de isquemia e resposta ao esforço

> Importância alta indica associação estatística na base estudada — não implica causalidade clínica.

### 7.2 SHAP (SHapley Additive exPlanations)

Utilizado `shap.TreeExplainer` aplicado ao classificador Random Forest com os dados de teste transformados. Dois plots gerados:

- **Summary plot (beeswarm):** mostra a direção do efeito de cada feature — valores altos em vermelho empurram a predição para risco (classe 1); em azul, reduzem o score
- **Bar plot:** importância média absoluta (|SHAP|) por feature — ranking de relevância global

O SHAP confirma e complementa a Feature Importance ao revelar a **direção** do impacto, não apenas a magnitude.

Figuras disponíveis em: `reports/figures/final_shap_summary.png` e `reports/figures/final_shap_bar.png`

---

## 8. Como Executar

### Pré-requisitos

- Python 3.10 ou superior
- Git

### Instalação

```bash
# 1. Clone o repositório
git clone https://github.com/joaomarcosribeiretee/tech-challenge-fiap-heart-disease.git
cd tech-challenge-fiap-heart-disease

# 2. Crie e ative o ambiente virtual
python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\Activate.ps1

# Linux / macOS
source .venv/bin/activate

# 3. Instale as dependências
pip install -r requirements.txt

# 4. Baixe o dataset no Kaggle e coloque em:
#    data/raw/raw_merged_heart_dataset.csv
#    https://www.kaggle.com/datasets/atousaomidvar/raw-merged-heart-dataset
```

### Executar os notebooks

```bash
# Inicie o Jupyter Lab
jupyter lab

# Ou Jupyter Notebook clássico
jupyter notebook
```

Execute os notebooks **na ordem abaixo** — cada etapa depende da anterior:

| Ordem | Arquivo | Etapa |
|-------|---------|-------|
| 1 | `notebooks/01_data_exploration.ipynb` | EDA |
| 2 | `notebooks/02_data_preprocessing.ipynb` | Pré-processamento |
| 3 | `notebooks/03_modeling.ipynb` | Modelagem comparativa |
| 4 | `notebooks/04a_model_training_tuning.ipynb` | Otimização RF |
| 5 | `notebooks/04b_model_evaluation_explainability.ipynb` | Avaliação final + SHAP |

> **Importante:** o notebook `04b` depende do arquivo `models/best_model.joblib` gerado pelo `04a`. Execute `04a` até o final antes de abrir `04b`.

### Executar todos os notebooks automaticamente (Windows)

```powershell
.\scripts\run_all_notebooks.ps1
```

### Usar o modelo treinado diretamente

```python
import joblib
import pandas as pd

# Carregar pipeline completo (pré-processamento + classificador)
pipeline = joblib.load("models/best_model.joblib")

# Exemplo de predição com novos dados
novo_paciente = pd.DataFrame([{
    "age": 55, "sex": 1, "cp": 2, "trestbps": 140,
    "chol": 260, "fbs": 0, "restecg": 1, "thalach": 150,
    "exang": 0, "oldpeak": 1.5, "slope": 2, "ca": 0, "thal": 2
}])

# Probabilidade de risco cardíaco (classe 1)
probabilidade = pipeline.predict_proba(novo_paciente)[:, 1]
threshold = 0.35
predicao = int(probabilidade[0] >= threshold)

print(f"Probabilidade de risco: {probabilidade[0]:.1%}")
print(f"Classificação (thr={threshold}): {'COM RISCO (1)' if predicao else 'SEM RISCO (0)'}")
```

### Demo Streamlit

```bash
streamlit run app/streamlit_app.py
```

Interface com formulário clínico, probabilidade de risco e threshold **0.35**. Inclui avisos de que o sistema é **ferramenta de apoio** — não substitui o médico.

### Docker (Streamlit)

```bash
# Na raiz do projeto (requer models/best_model.joblib e data/processed/)
docker build -t heart-disease-app .
docker run -p 8501:8501 heart-disease-app
```

Acesse: http://localhost:8501

### Relatório técnico

Documento completo para entrega em PDF: `reports/technical_report.md` (pré-processamento, modelos, resultados, explicabilidade, ética).

---

## 9. Dependências

Principais bibliotecas utilizadas (versões fixadas em `requirements.txt`):

| Biblioteca | Versão | Uso |
|------------|--------|-----|
| `scikit-learn` | 1.8.0 | Pipeline, modelos, métricas |
| `xgboost` | última | Classificador XGBoost |
| `shap` | última | Explicabilidade SHAP |
| `pandas` | 3.0.3 | Manipulação de dados |
| `numpy` | 2.4.6 | Operações numéricos |
| `matplotlib` | 3.10.9 | Visualizações |
| `seaborn` | 0.13.2 | Visualizações estatísticas |
| `joblib` | 1.5.3 | Persistência de modelos |
| `scipy` | 1.17.1 | Estatísticas |
| `jupyterlab` | 4.5.7 | Interface de notebooks |

---

## 10. Limitações e Considerações Éticas

### Limitações técnicas

| Limitação | Descrição |
|-----------|-----------|
| **Tamanho da amostra** | 894 registros únicos após limpeza — pequeno para generalização robusta |
| **Origem dos dados** | Dataset de pesquisa retrospectivo (UCI), não coletado em fluxo clínico real |
| **Intervalo de confiança** | Recall 91,7% no teste com IC 95% (Wilson): [81,9%, 96,4%] — amostra pequena (n=60 positivos) |
| **Representatividade** | Predominância masculina (~69%) — desempenho pode variar em populações diferentes |
| **Calibração** | As probabilidades do Random Forest não são perfeitamente calibradas |
| **Dados retrospectivos** | Performance em produção real pode ser menor que nos dados históricos |

### Uso adequado vs inadequado

| Uso adequado | Uso inadequado |
|---|---|
| Priorização de fila para avaliação cardiológica | Substituir eletrocardiograma ou exame físico |
| Segunda opinião estatística em prontuário eletrônico | Decisão terapêutica autônoma |
| Pesquisa operacional e protótipo acadêmico | Implantação clínica sem validação externa e aprovação regulatória |

### Riscos éticos e mitigações

| Risco | Mitigação implementada |
|-------|----------------------|
| Falso negativo (risco não detectado) | Threshold conservador (0.35) priorizando Recall |
| Viés algorítmico por subgrupo | Discussão explícita; auditoria por subgrupos recomendada |
| Opacidade do modelo | Feature Importance + SHAP para transparência |
| Autonomia excessiva | Disclaimers em todos os notebooks; médico mantém decisão final |

---

## Referências

- **UCI Heart Disease Dataset:** Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1988). *Heart Disease*. UCI Machine Learning Repository.
- **Scikit-learn:** Pedregosa et al. (2011). *Scikit-learn: Machine Learning in Python*. JMLR.
- **SHAP:** Lundberg, S. M., & Lee, S.-I. (2017). *A Unified Approach to Interpreting Model Predictions*. NeurIPS.
- **XGBoost:** Chen, T., & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System*. KDD.

---

## Autor

**João Marcos Ribeirete Garbelini**
Pós-Graduação em Inteligência Artificial para Desenvolvedores — FIAP PosTech
Tech Challenge — Fase 1

---

*Este projeto foi desenvolvido exclusivamente para fins acadêmicos no contexto do Tech Challenge da FIAP PosTech. O modelo não é certificado para uso clínico.*
