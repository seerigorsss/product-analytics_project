# Образ пайплайна PA-S3: всё окружение проекта, без ручной установки.
#   docker compose up --build                    — весь пайплайн + выполнение ноутбука pa_s3 (см. docker-compose.yml)
#   docker run --rm -v "$PWD:/app" kkbox-pa-s3 --stages model   — отдельные этапы
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLBACKEND=Agg

# libgomp1 — OpenMP для XGBoost и scikit-learn; p7zip-full — распаковка архивов Kaggle (.7z)
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 p7zip-full \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

# код проекта (данные и окружения исключены в .dockerignore)
COPY . .

ENTRYPOINT ["python", "-m", "pipeline"]
CMD ["--notebook"]
