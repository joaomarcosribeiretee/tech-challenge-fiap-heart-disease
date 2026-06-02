# -*- coding: utf-8 -*-
"""
Aplicação Streamlit — Predição de Risco Cardíaco
Tech Challenge FIAP PosTech — IA para Devs
Aluno: João Marcos Ribeirete Garbelini
"""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# ── configuração da página ─────────────────────────────────────────────────────
st.set_page_config(
    page_title="Risco Cardíaco — FIAP PosTech",
    page_icon="🫀",
    layout="centered",
)

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "best_model.joblib"
THRESHOLD = 0.35


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


# ── cabeçalho ─────────────────────────────────────────────────────────────────
st.title("🫀 Predição de Risco Cardíaco")
st.caption("FIAP PosTech — IA para Devs | Tech Challenge Fase 1")
st.markdown(
    """
    > **Aviso clínico:** esta ferramenta é um **apoio à triagem** baseado em
    > Machine Learning. O médico sempre tem a palavra final no diagnóstico.
    > Não substitui avaliação profissional, exame físico ou protocolo hospitalar.
    """
)
st.divider()

# ── formulário de entrada ──────────────────────────────────────────────────────
st.subheader("Dados do paciente")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Idade (anos)", min_value=1, max_value=120, value=55)
    sex = st.selectbox("Sexo", options=[0, 1], format_func=lambda x: "Feminino" if x == 0 else "Masculino")
    cp = st.selectbox(
        "Tipo de dor torácica (cp)",
        options=[0, 1, 2, 3],
        format_func=lambda x: {
            0: "0 — Angina típica",
            1: "1 — Angina atípica",
            2: "2 — Dor não anginosa",
            3: "3 — Assintomático",
        }[x],
    )
    trestbps = st.number_input("Pressão arterial em repouso (mmHg)", min_value=80, max_value=220, value=130)
    chol = st.number_input("Colesterol sérico (mg/dl)", min_value=100, max_value=600, value=240)
    fbs = st.selectbox(
        "Glicemia em jejum > 120 mg/dl (fbs)",
        options=[0, 1],
        format_func=lambda x: "Não" if x == 0 else "Sim",
    )
    restecg = st.selectbox(
        "Resultado ECG em repouso (restecg)",
        options=[0, 1, 2],
        format_func=lambda x: {
            0: "0 — Normal",
            1: "1 — Anormalidade ST-T",
            2: "2 — Hipertrofia ventricular esquerda",
        }[x],
    )

with col2:
    thalach = st.number_input("Frequência cardíaca máxima (bpm)", min_value=60, max_value=220, value=150)
    exang = st.selectbox(
        "Angina induzida por exercício (exang)",
        options=[0, 1],
        format_func=lambda x: "Não" if x == 0 else "Sim",
    )
    oldpeak = st.number_input(
        "Depressão ST induzida por exercício (oldpeak)",
        min_value=0.0, max_value=10.0, value=1.0, step=0.1,
    )
    slope = st.selectbox(
        "Inclinação do segmento ST (slope)",
        options=[0, 1, 2],
        format_func=lambda x: {
            0: "0 — Descendente",
            1: "1 — Plana",
            2: "2 — Ascendente",
        }[x],
    )
    ca = st.selectbox(
        "Vasos principais visualizados (ca)",
        options=[0, 1, 2, 3],
        format_func=lambda x: f"{x} vaso(s)",
    )
    thal = st.selectbox(
        "Perfusão miocárdica (thal)",
        options=[1, 2, 3],
        format_func=lambda x: {
            1: "1 — Normal",
            2: "2 — Defeito fixo",
            3: "3 — Defeito reversível",
        }[x],
    )

# ── predição ──────────────────────────────────────────────────────────────────
st.divider()

if st.button("Calcular risco cardíaco", type="primary", use_container_width=True):
    try:
        pipeline = load_model()

        entrada = pd.DataFrame([{
            "age": age, "sex": sex, "cp": cp, "trestbps": trestbps,
            "chol": chol, "fbs": fbs, "restecg": restecg, "thalach": thalach,
            "exang": exang, "oldpeak": oldpeak, "slope": slope, "ca": ca, "thal": thal,
        }])

        probabilidade = pipeline.predict_proba(entrada)[:, 1][0]
        predicao = int(probabilidade >= THRESHOLD)

        st.subheader("Resultado")
        col_res1, col_res2 = st.columns(2)

        with col_res1:
            st.metric(
                label="Probabilidade de risco",
                value=f"{probabilidade:.1%}",
                delta=f"threshold = {THRESHOLD}",
            )
        with col_res2:
            if predicao == 1:
                st.error("🔴 **ALTO RISCO** — recomenda-se avaliação cardiológica")
            else:
                st.success("🟢 **BAIXO RISCO** — manter acompanhamento preventivo")

        st.progress(float(probabilidade), text=f"Score de risco: {probabilidade:.3f}")

        with st.expander("Sobre o modelo e o threshold"):
            st.markdown(f"""
            - **Modelo:** Random Forest otimizado (`RandomizedSearchCV`, cv=5, scoring=recall)
            - **Threshold:** {THRESHOLD} — escolhido para priorizar Recall (reduzir falsos negativos)
            - **Recall no teste:** ~82% — o modelo identifica ~82% dos pacientes com risco real
            - **Precision no teste:** ~74% — ~26% dos alertas são falsos positivos (investigação adicional)
            - **ROC-AUC:** ~0.88 — boa capacidade discriminativa geral
            - **Dataset de treino:** 894 registros únicos (UCI Heart Disease mergeado)

            Em triagem cardíaca, um **falso negativo** (liberar paciente com risco) é mais grave
            que um **falso positivo** (encaminhar paciente saudável para exame). Por isso o
            threshold é conservador (0.35 < 0.50 padrão).
            """)

    except FileNotFoundError:
        st.error(
            "Modelo não encontrado. Execute os notebooks na ordem correta "
            "(04a → 04b) para gerar `models/best_model.joblib`."
        )

# ── rodapé ────────────────────────────────────────────────────────────────────
st.divider()
st.caption(
    "Desenvolvido por **João Marcos Ribeirete Garbelini** | "
    "FIAP PosTech — IA para Devs | Tech Challenge Fase 1 | "
    "Modelo não certificado para uso clínico."
)
