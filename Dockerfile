# Emotion API on CPU. The model is not in the image: mount models/ at /app/models.
# MoodNote-Backend's docker-compose.caddy.yml builds and runs this. The API has no
# authentication, so never publish its port.
FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MOODNOTE_LOG_TO_FILE=0

WORKDIR /app

# CPU wheel first: the default PyPI torch pulls gigabytes of CUDA libraries.
# 2.10.0+cpu satisfies requirements-serve.txt's torch==2.10.0, so pip keeps it.
RUN pip install --no-cache-dir torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu

COPY requirements-serve.txt ./
RUN pip install --no-cache-dir -r requirements-serve.txt

COPY configs ./configs
COPY src ./src

RUN useradd --no-create-home app
USER app

EXPOSE 8000

# /health answers 200 even when the model failed to load, so check model_loaded.
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD ["python", "-c", "import json, sys, urllib.request as r; sys.exit(not json.load(r.urlopen('http://127.0.0.1:8000/health'))['data']['model_loaded'])"]

# Not `python -m src.api.app`: that reads reload: true from configs/api_config.yaml.
CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
