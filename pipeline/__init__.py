"""Пайплайн PA-S3: модели оттока и прогноз ключевых метрик KKBox.

Этапы: extract → validate → transform → model → forecast → report.
Каждый этап кэширует результат в data/processed/<режим>/s3/<этап>/ и пропускается,
если не изменились его код, параметры и входы (см. pipeline/cache.py).

    python -m pipeline                    # все этапы (готовые берутся из кэша)
    python -m pipeline --force model      # пересчитать этап model и всё, что от него зависит
    python -m pipeline --notebook         # в конце выполнить pa_s3_churn_forecast.ipynb
"""

STAGES = ["extract", "validate", "transform", "model", "forecast", "report"]


def run(stages=None, force=(), notebook=False):
    """Запуск из Python, например из ноутбука: результат — словарь {этап: метаданные кэша}."""
    from .cache import run_pipeline  # noqa: PLC0415 — импорт по требованию, чтобы пакет грузился быстро

    return run_pipeline(stages=stages, force=force, notebook=notebook)
