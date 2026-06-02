FROM python:3.11-slim

WORKDIR /app

# Dependências do sistema
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copia e instala dependências Python
COPY requirements.txt .
RUN pip install --no-cache-dir \
    scikit-learn==1.8.0 \
    xgboost \
    shap \
    pandas==3.0.3 \
    numpy==2.4.6 \
    matplotlib==3.10.9 \
    seaborn==0.13.2 \
    joblib==1.5.3 \
    streamlit

# Copia o projeto
COPY src/ ./src/
COPY models/ ./models/
COPY app/ ./app/
COPY data/processed/ ./data/processed/

# Porta padrão do Streamlit
EXPOSE 8501

# Healthcheck
HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health || exit 1

CMD ["streamlit", "run", "app/streamlit_app.py", \
     "--server.port=8501", \
     "--server.address=0.0.0.0", \
     "--server.headless=true"]
