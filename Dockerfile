# Scoring API image: FastAPI + the frozen final model (XGBoost + Platt + threshold).
# Build after the model exists:  python -m credit.explain   (writes data/interim/final_model.joblib)
#   docker build -t credit-scoring .
#   docker run -p 8000:8000 credit-scoring      -> http://localhost:8000/docs
FROM python:3.11-slim

# XGBoost needs the OpenMP runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY api/requirements.txt api/requirements.txt
RUN pip install --no-cache-dir -r api/requirements.txt

# Same layout as the repo, so credit.features.ROOT resolves to /app and config paths still work
COPY configs/ configs/
COPY src/ src/
COPY api/ api/
COPY data/interim/final_model.joblib data/interim/final_model.joblib
ENV PYTHONPATH=/app/src:/app \
    PYTHONUNBUFFERED=1

RUN useradd --create-home scorer
USER scorer

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
