# Relatório Técnico — Predição de Risco Cardíaco

**FIAP PosTech — IA para Devs | Tech Challenge Fase 1**
**Aluno:** João Marcos Ribeirete Garbelini
**Data:** Junho de 2026

### Links de entrega

| Recurso | URL |
|---------|-----|
| Repositório Git | https://github.com/joaomarcosribeiretee/tech-challenge-fiap-heart-disease |
| Vídeo de apresentação (YouTube — não listado) | https://www.youtube.com/watch?v=rHZVZQ1QG5Q |
| Dataset (Kaggle) | https://www.kaggle.com/datasets/atousaomidvar/raw-merged-heart-dataset |
| Relatório técnico (este documento) | `reports/technical_report.md` |

> O PDF enviado na plataforma FIAP é montado a partir deste relatório, das figuras em `reports/figures/` e dos notebooks executados.

---

## 1. Introdução e Problema de Negócio

Doenças cardiovasculares são a principal causa de morte no mundo. A identificação precoce de pacientes em risco é um dos maiores desafios da medicina preventiva: o acesso a cardiologistas é limitado, exames especializados têm custo elevado e triagens tardias resultam em emergências evitáveis.

Este projeto propõe um **sistema de apoio à decisão médica** baseado em Machine Learning supervisionado. A partir de dados clínicos tabulares coletados em consulta, o modelo classifica pacientes como **baixo risco (0)** ou **alto risco (1)** de doença cardíaca, fornecendo uma probabilidade calibrada para orientar a priorização da investigação.

**O médico sempre tem a palavra final.** Este sistema é uma ferramenta de apoio à triagem — não substitui avaliação profissional, exame físico ou protocolo hospitalar.

### Objetivo técnico

Desenvolver, treinar, avaliar e interpretar um pipeline completo de classificação binária supervisionada, seguindo o fluxo: Dataset → EDA → Pré-processamento → Correlação → Treino → Avaliação → Explicabilidade → Discussão crítica.

---

## 2. Dataset

### Fonte e características

Dataset **Raw Merged Heart Dataset** — merge das bases UCI (Cleveland, Hungarian, Switzerland, VA Long Beach).

- **Kaggle:** https://www.kaggle.com/datasets/atousaomidvar/raw-merged-heart-dataset  
- **UCI:** https://archive.ics.uci.edu/ml/datasets/heart+disease  
- **Arquivo local:** `data/raw/raw_merged_heart_dataset.csv` (não versionado no Git — baixar do Kaggle após clonar o repositório e renomear se necessário)

| Atributo | Bruto | Após limpeza |
|----------|-------|-------------|
| Registros | 2.181 | 894 |
| Features | 13 | 13 |
| Target | Binário (0/1) | Balanceado ~50/50 |

### Principais achados da EDA

- **59% de duplicatas** no dataset bruto — removidas antes do split para evitar memorização e inflação de métricas
- Valores ausentes mascarados como `"?"` em `ca` (~13%), `thal` (~12%) e `slope` (~9%)
- Tipos heterogêneos: colunas numéricas armazenadas como string no CSV bruto
- Predominância masculina (~69%) — fator de representatividade documentado
- Classes **praticamente balanceadas** (50.4% / 49.6%) — não exige reamostragem

### Features

**Numéricas contínuas:** `age`, `trestbps`, `chol`, `thalach`, `oldpeak`

**Categóricas codificadas:** `sex`, `cp`, `fbs`, `restecg`, `exang`, `slope`, `ca`, `thal`

### Correlação com o target

Pearson para variáveis numéricas e **Cramér's V** para categóricas (método adequado para dados nominais/ordinais, baseado em Chi-quadrado).

Variáveis com maior associação observada com o target: `cp` (tipo de dor torácica), `slope` (inclinação ST), `thalach` (frequência cardíaca máxima), `exang` (angina por exercício), `oldpeak` (depressão ST) e `ca` (número de vasos). Resultado coerente com a literatura cardiológica.

---

## 3. Metodologia

### 3.1 Pré-processamento

Todas as etapas de transformação foram implementadas como **Pipeline sklearn**, garantindo que nenhuma estatística do conjunto de validação ou teste vaze para o treinamento.

| Etapa | Estratégia | Justificativa |
|-------|-----------|---------------|
| Valores ausentes (`"?"`) | `SimpleImputer(median)` numérico, `mode` categórico | Imputação robusta a outliers |
| Escalonamento | `StandardScaler` | Necessário para KNN e Logistic Regression |
| Codificação | `OneHotEncoder(handle_unknown='ignore')` | Evita ordem artificial entre categorias |
| Duplicatas | Removidas antes do split | Previne mesmo registro em treino e teste |
| Códigos inválidos | Marcados como `NaN` | Conservador — não força recodificação arbitrária |

### 3.2 Divisão dos dados

Split estratificado **70% treino / 15% validação / 15% teste** com `random_state=42`:

| Conjunto | n | Uso |
|---------|---|-----|
| Treino | 625 | `fit` do Pipeline (pré-processamento + modelo) |
| Validação | 134 | Comparação dos 4 classificadores e seleção do modelo |
| Teste | 135 | Avaliação final — usado uma única vez após todas as decisões |

### 3.3 Modelos avaliados

Quatro classificadores treinados com o **mesmo pipeline de pré-processamento**, garantindo comparação justa:

| Modelo | Accuracy (val) | Recall (val) | F1 (val) | ROC-AUC (val) |
|--------|----------------|-------------|---------|--------------|
| **Random Forest** | **0.8134** | 0.7627 | **0.7826** | **0.8859** |
| XGBoost | 0.8060 | 0.7627 | 0.7759 | 0.8762 |
| Logistic Regression | 0.7612 | 0.7458 | 0.7333 | 0.8371 |
| KNN | 0.7090 | 0.6441 | 0.6609 | 0.8076 |

**Random Forest selecionado:** melhor F1 e ROC-AUC na validação; capacidade natural de capturar interações não lineares entre features clínicas; suporta Feature Importance e SHAP de forma direta.

### 3.4 Otimização do Random Forest

**Busca de hiperparâmetros:** `RandomizedSearchCV(n_iter=20, cv=5, scoring="recall", n_jobs=1, random_state=42)`

O uso de `scoring="recall"` é fundamental: alinha a função de otimização com o objetivo clínico declarado — **minimizar falsos negativos** (pacientes com risco classificados como saudáveis).

**Espaço de busca** (enxuto para ~600 amostras de treino):

```
n_estimators:      [100, 200, 300]
max_depth:         [5, 8, 10, 12, 15]
min_samples_split: [2, 5, 10, 15]
min_samples_leaf:  [2, 4, 8, 12]
max_features:      ["sqrt", "log2"]
criterion:         ["gini", "entropy"]
class_weight:      [None, "balanced"]
```

**Melhor combinação (CV recall = 0,7661):** `n_estimators=100`, `max_depth=15`, `min_samples_leaf=12`, `criterion=entropy`, `class_weight=balanced`, `max_features=sqrt`.

### 3.5 Ajuste de threshold

O threshold padrão (0.50) foi substituído por **0.35**, selecionado por análise da curva Precision-Recall e `threshold_sweep` na validação.

Em triagem cardíaca:
- **Falso negativo (FN):** paciente com risco liberado → potencial evento cardíaco não tratado → **custo grave**
- **Falso positivo (FP):** paciente saudável encaminhado → exame de confirmação → custo moderado

A análise de custo paramétrica (C_FN=10, C_FP=1) confirma que thresholds entre 0.30–0.40 minimizam o custo esperado neste contexto.

### 3.6 Decomposição dos ganhos

Para distinguir a contribuição real de cada fator, avaliamos as 4 combinações (baseline/otimizado × thr=0.50/0.35) na validação:

| Configuração | Threshold | Recall (val) | Precision (val) |
|---|---|---|---|
| RF Baseline | 0.50 | 0.7797 | 0.7931 |
| RF Baseline | 0.35 | 0.8644 | 0.7183 |
| RF Otimizado | 0.50 | 0.7966 | 0.7344 |
| **RF Otimizado** | **0.35** | **0.9322** | **0.6707** |

O **ajuste de threshold** é o principal driver do ganho de Recall (baseline 0.50 → 0.35: +8,5 pp). O **tuning** com `scoring="recall"` reforça sensibilidade e regularização (comparar baseline vs otimizado em thr=0.50: +1,7 pp de Recall).

---

## 4. Resultados

### 4.1 Métricas no conjunto de teste (n=135)

| Métrica | Valor | Contexto clínico |
|---------|-------|-----------------|
| **Recall** | **0.9167** | 91,7% dos pacientes de risco identificados |
| Precision | 0.6471 | 35,3% dos alertas são falsos positivos |
| F1-Score | 0.7586 | Equilíbrio P/R |
| Accuracy | 0.7407 | Adequada para dataset balanceado |
| **ROC-AUC** | **0.8851** | Forte capacidade discriminativa |

**Matriz de confusão:**

| | Predito: sem risco | Predito: com risco |
|---|---|---|
| **Real: sem risco** | TN = 45 | FP = 30 |
| **Real: com risco** | **FN = 5** | TP = 55 |

**5 falsos negativos** em 60 pacientes com risco real (8,3%) — o tipo de erro mais crítico em triagem.

> Fonte canônica reprodutível: `src/tuning.py` (`CHOSEN_THRESHOLD=0.35`, `random_state=42`) e notebook `04b_model_evaluation_explainability.ipynb`.

### 4.2 Intervalo de confiança (IC 95% de Wilson)

Com TP=55, FN=5 (60 positivos reais no teste):

**Recall: 0.9167 — IC 95% (Wilson): [0.819, 0.964] → [81,9%, 96,4%]**

A incerteza estatística é inerente ao tamanho da amostra. O resultado deve ser interpretado como estimativa em intervalo, não ponto fixo.

### 4.3 Validação cruzada estratificada (10-fold, n=894)

| Métrica | Média | DP | Mín | Máx |
|---------|-------|-----|-----|-----|
| Recall | 0.7688 | ±0.0792 | 0.65 | 0.95 |
| Precision | 0.7952 | ±0.0794 | 0.66 | 0.91 |
| F1 | 0.7773 | ±0.0513 | 0.69 | 0.85 |
| ROC-AUC | 0.8872 | ±0.0325 | 0.83 | 0.94 |

O resultado no split fixo (Recall=0.917) está dentro do intervalo K-Fold [0.65, 0.95], confirmando que o split não foi anormalmente favorável. O desvio padrão alto em Recall (±7.9pp) reflete a variabilidade esperada para um dataset de 894 registros.

### 4.4 Análise de custo

Com C_FN=10 e C_FP=1 (falso negativo é 10× mais custoso), o threshold de 0.35 apresenta custo total esperado menor do que o threshold padrão (0.50), validando a escolha conservadora.

---

## 5. Explicabilidade

### 5.1 Feature Importance (por variável clínica — OHE agregado)

Após OneHotEncoding, as importâncias foram somadas por feature original para uma visão clinicamente interpretável:

| Feature | Importância (%) | Interpretação clínica |
|---------|----------------:|----------------------|
| `cp` | 27,5% | Tipo de dor torácica — principal indicador de investigação isquêmica |
| `thal` | 18,0% | Perfusão miocárdica |
| `slope` | 10,4% | Inclinação do segmento ST |
| `oldpeak` | 9,2% | Depressão ST — indicador direto de isquemia |
| `exang` | 7,1% | Angina induzida por exercício |
| `restecg` | 5,5% | ECG em repouso |
| `thalach` | 5,3% | Frequência cardíaca máxima |
| `age` | 5,0% | Fator de risco progressivo |
| demais | menos de 5% cada | Contribuições secundárias |

> Importância alta indica **associação estatística** na base estudada — não implica causalidade clínica.

### 5.2 SHAP (SHapley Additive exPlanations)

**SHAP global (TreeExplainer):** confirma `cp`, `thal` e `slope` como features mais influentes — coerente com a Feature Importance agregada e com a EDA (Cramér's V). O beeswarm plot mostra a **direção** do efeito: valores que empurram a predição para maior risco (vermelho) ou menor risco (azul).

**SHAP individual — Falso Negativo (caso crítico):** o force plot do FN revela quais features específicas puxaram a probabilidade abaixo do threshold naquele paciente — informação essencial para o médico questionar a predição e investigar o caso mesmo com alerta negativo do sistema.

### 5.3 Partial Dependence Plots (PDP)

PDPs para `age`, `thalach` e `oldpeak` mostram relações marginais não lineares:
- `thalach`: curva não monotônica — frequência muito baixa ou muito alta associada a padrões distintos
- `oldpeak`: crescimento monotônico — depressão ST mais alta aumenta consistentemente a probabilidade de risco
- `age`: crescimento gradual após os 50 anos

### 5.4 Calibração das probabilidades

A curva de calibração (reliability curve) mostra que o Random Forest tende a super-estimar as probabilidades nos extremos (comportamento em S característico). Isso significa que p=0.35 pode corresponder a um risco real diferente de 35%. A análise do histograma de probabilidades confirma boa separação entre classes — o threshold opera em região de baixa sobreposição.

---

## 6. Análise ética e de equidade

### 6.1 Análise por subgrupos (sexo)

Com ~69% de homens no dataset, verificou-se o desempenho separado por sexo no conjunto de teste:

| Subgrupo | n (teste) | Recall | Precision | ROC-AUC |
|---------|----------:|-------:|----------:|--------:|
| Feminino | 36 | 1,0000 | 0,6000 | 0,9722 |
| Masculino | 99 | 0,8958 | 0,6615 | 0,8583 |

**Diferença de Recall entre subgrupos: ~10,4 pp** — possível alerta de viés (amostra masculina maior no treino). Com n=135 no teste, os resultados por subgrupo têm alta incerteza e devem ser interpretados como indicativos. Validação em amostra maior é necessária antes de qualquer uso clínico.

### 6.2 Riscos éticos e mitigações

| Risco | Mitigação implementada |
|-------|----------------------|
| Falso negativo (risco não detectado) | Threshold conservador (0.35), Recall=91.7% |
| Viés por predominância masculina | Análise de subgrupo documentada |
| Opacidade do modelo | Feature Importance agregada + SHAP global e individual |
| Autonomia excessiva da IA | Disclaimers em todos os notebooks, relatório e aplicação |
| Calibração inadequada | Curva de calibração documentada; limitação reconhecida |

### 6.3 Uso adequado vs inadequado

| Uso adequado | Uso inadequado |
|---|---|
| Priorizar fila para avaliação cardiológica | Substituir ECG, exame físico ou protocolo |
| Segunda opinião estatística em prontuário | Decisão terapêutica autônoma |
| Protótipo de pesquisa operacional | Implantação regulatória sem validação externa |

---

## 7. Limitações

1. **Tamanho da amostra:** 894 registros únicos após limpeza — pequeno para generalização robusta. IC 95% do Recall no teste: [81,9%, 96,4%] reflete a incerteza.

2. **Origem retrospectiva:** dataset histórico de pesquisa (UCI), não coletado em fluxo clínico real. Performance em produção pode ser menor.

3. **Representatividade:** predominância masculina (~69%). O modelo pode ter padrões mais robustos para homens.

4. **Calibração:** Random Forest produz probabilidades não perfeitamente calibradas. O threshold de 0.35 é operacional, não probabilístico.

5. **Features tabular-only:** o modelo não acessa contexto clínico integral (histórico, sintomas, outros exames). Usa apenas as 13 variáveis disponíveis no dataset.

6. **Variabilidade do K-Fold:** Recall médio de 76.9% no K-Fold vs 91.7% no split fixo — a diferença é estatisticamente plausível mas indica que o resultado de thr=0.35 pode ser parcialmente favorável ao split específico.

---

## 8. Conclusão

Este projeto demonstrou que é possível construir um pipeline de Machine Learning supervisionado **robusto, reprodutível e clinicamente orientado** para predição de risco cardíaco, utilizando dados tabulares simples coletados em consulta.

### Principais contribuições

- **Pipeline anti-leakage:** todas as transformações aprendidas exclusivamente no treino
- **Orientação clínica na otimização:** `scoring="recall"` alinha a busca de hiperparâmetros com o objetivo médico real
- **Decomposição honesta dos ganhos:** distingue contribuição do tuning vs ajuste de threshold
- **Explicabilidade completa:** Feature Importance agregada, SHAP global e individual (incluindo análise do FN), PDP
- **Análise de custo paramétrica:** justifica quantitativamente o threshold conservador
- **Robustez validada:** K-Fold 10-fold confirma estabilidade do ROC-AUC (0.887 ± 0.033)

### Resultado principal

O modelo final (Random Forest otimizado, threshold=0.35) alcançou **Recall de 91.7%** no conjunto de teste independente (FN=5 em 60 pacientes de risco), com ROC-AUC de **0.885**. Estes resultados são adequados para uma ferramenta de apoio à triagem em contexto de pesquisa acadêmica.

### Artefatos e reprodutibilidade

| Artefato | Caminho |
|----------|---------|
| Notebooks (EDA → entrega) | `notebooks/01` … `04b` |
| Código modular | `src/` |
| Modelo final | `models/best_model.joblib` |
| Demo Streamlit | `app/streamlit_app.py` |
| Container | `Dockerfile` |

### Trabalhos futuros

1. Validação externa em dataset independente com distribuição demográfica diferente
2. Calibração de probabilidades (Platt Scaling ou Isotonic Regression) para uso do score como probabilidade real
3. Auditoria de equidade em subgrupos com amostra maior
4. Coleta de dados longitudinais para análise de performance ao longo do tempo

---

## 9. Referências

- **UCI Heart Disease Dataset:** Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1988). *Heart Disease*. UCI Machine Learning Repository.
- **Scikit-learn:** Pedregosa et al. (2011). *Scikit-learn: Machine Learning in Python*. JMLR, 12, 2825–2830.
- **SHAP:** Lundberg, S. M., & Lee, S.-I. (2017). *A Unified Approach to Interpreting Model Predictions*. NeurIPS.
- **XGBoost:** Chen, T., & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System*. KDD.
- **Cramér's V:** Cramér, H. (1946). *Mathematical Methods of Statistics*. Princeton University Press.
- **Wilson CI:** Wilson, E. B. (1927). *Probable inference, the law of succession, and statistical inference*. JASA.

---

*Desenvolvido para fins acadêmicos no contexto do Tech Challenge FIAP PosTech — IA para Devs, Fase 1.*
*O modelo não é certificado para uso clínico sem validação regulatória.*
