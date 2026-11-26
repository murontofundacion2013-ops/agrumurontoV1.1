# Imagen base ligera Python 3.11 para Google Cloud Run (Puerto 7860)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=7860 \
    GRADIO_SERVER_NAME="0.0.0.0" \
    GRADIO_SERVER_PORT=7860

WORKDIR /app

# Dependencias mínimas del sistema para compilación científica y SSL
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# Copiar código fuente bajo arquitectura SOLID
COPY config/ ./config/
COPY src/ ./src/
COPY tests/ ./tests/
COPY app.py .

# Pre-entrenar artefactos durante el build de la imagen para cold starts < 2s en Cloud Run
RUN python -m src.models.train_pipeline

# Usuario no-root por seguridad en producción GCP
RUN useradd -m -u 1000 agromuronto && chown -R agromuronto:agromuronto /app
USER agromuronto

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:7860/ || exit 1

CMD ["python", "app.py"]