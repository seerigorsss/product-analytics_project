"""Параметры пайплайна.

Параметры запуска (режим данных, выборка, память, потоки) берутся так же, как в ноутбуках PA-S1 и PA-S2:
из переменных окружения KKBOX_* или из файла .env в корне репозитория (переменная окружения важнее).

Параметры анализа PA-S1 повторены без изменений — определения между сдачами не меняются.
Параметры PA-S3 (сид, разбиение, модели, допущения о цене ошибок, прогноз) зафиксированы здесь
до обучения моделей и до просмотра отложенной выборки.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent  # корень репозитория


def load_env_file(path: Path = ROOT / ".env") -> dict:
    """Строки KKBOX_* из .env (как в ноутбуках): переменная окружения, заданная в терминале, важнее."""
    loaded = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = (part.strip() for part in line.split("=", 1))
            value = value.split("#", 1)[0].strip().strip('"').strip("'")
            if key.startswith("KKBOX_") and key not in os.environ:
                os.environ[key] = value
                loaded[key] = value
    return loaded


ENV_FROM_FILE = load_env_file()


def param(name: str, default: str) -> str:
    value = os.getenv(name, "").split("#", 1)[0].strip().strip('"').strip("'").strip()
    return value or default


# ── параметры анализа PA-S1: те же значения ──
START, END = "2015-01-01", "2017-03-31"   # окно наблюдения логов и транзакций
CHURN_WINDOW = 30                         # дней на продление после окончания оплаченного периода
EARLY_RENEWAL = 15                        # транзакция раньше чем за 15 дней до конца периода — смена плана
OBS_END = str((pd.Timestamp(END) - pd.Timedelta(days=CHURN_WINDOW)).date())
ENGAGED_DAYS = 8                          # вовлечённый месяц: ≥ 8 дней прослушивания (North Star EPS)
SECS_PER_DAY = 86_400
GROSS_MARGIN = 0.30                       # допущение о валовой марже, PA-S1 §6.3
MIN_CELL = 50                             # минимальный размер публикуемой группы, PA-S1 §7
PLOT_FROM = "2015-04"                     # первые 3 месяца — «прогрев»: подписки до 2015 г. не видны
MONTHS = [str(p) for p in pd.period_range(START, END, freq="M")]
LAST_MONTH = pd.Period(END, "M")
BASE_MONTHS = [str(LAST_MONTH - i) for i in (2, 1, 0)]   # база EPS и DAU в PA-S1

# ── PA-S3 · задача оттока ──
SEED = 20261211
# Набор меток → дата среза (момент прогноза). Признаки считаются только по данным СТРОГО ДО среза.
# Метки KKBox: подписка закончилась в этом месяце, отток = нет новой действующей подписки 30 дней после окончания.
LABEL_SETS = {
    "2017-02": {"snapshot": "2017-02-01", "role": "train"},     # обучение + валидация (случайные 20 %)
    "2017-03": {"snapshot": "2017-03-01", "role": "holdout"},   # отложенная выборка: следующий месяц, не трогаем до оценки
}
TRAIN_MONTH = next(m for m, v in LABEL_SETS.items() if v["role"] == "train")
HOLDOUT_MONTH = next(m for m, v in LABEL_SETS.items() if v["role"] == "holdout")

# ── PA-S3 · лаг меток: имитация прода на дату скоринга отложенного месяца ──
# Исход метки месяца M известен только через 30 дней после окончания подписки — к концу месяца M + 1.
# Поэтому на 1 марта 2017 г. (скоринг отложенного марта) февральских исходов ещё нет: модель в проде могла бы
# учиться только на окончаниях, у которых окончание + 30 дней < 1 марта, то есть до 29 января включительно.
# Официальных меток KKBox за январь нет, поэтому ранние метки строятся правилом оттока PA-S1 (§3) только
# по транзакциям, известным к дате known_by. Февральские метки по правилу нужны для разложения разницы:
# «другое определение метки» (официальная → правило, тот же месяц) и «лаг» (февраль → январь).
PROD_DATE = LABEL_SETS[HOLDOUT_MONTH]["snapshot"]             # дата, на которую имитируем прод: 2017-03-01
RULE_LABEL_SETS = {
    "2017-01": {"snapshot": "2017-01-01", "known_by": PROD_DATE, "role": "prod"},
    "2017-02": {"snapshot": "2017-02-01", "known_by": "2017-04-01", "role": "same_month"},   # 28.02 + 30 дней < 01.04
}
LAG_SCENARIOS = {   # обучающий набор → описание; проверка у всех — официальные метки отложенного месяца
    "official": {"features": f"features_{TRAIN_MONTH}", "label": f"официальные метки {TRAIN_MONTH}",
                 "known_by": "≈ 2017-03-30", "available_at_prod": False},
    "rule_same_month": {"features": "features_2017-02_rule", "label": "правило PA-S1, окончания 2017-02",
                        "known_by": "2017-03-30", "available_at_prod": False},
    "rule_prod": {"features": "features_2017-01_rule", "label": "правило PA-S1, окончания 2017-01-01…29",
                  "known_by": PROD_DATE, "available_at_prod": True},
}
VALID_SHARE = 0.20            # доля обучающего месяца под валидацию: ранняя остановка XGBoost и выбор порога
ACTIVITY_LOOKBACK = 180       # дней логов до среза для признаков активности
TOP_CATEGORIES = {"last_method": 12, "city": 10, "registered_via": 6, "gender": 3}  # one-hot: самые частые в обучении

MODEL_PARAMS = {
    "logreg": {"alpha": 1.0, "max_iter": 3000},   # alpha = 1/C: в sklearn 1.10 параметр C устарел
    "random_forest": {"n_estimators": 200, "max_depth": 14, "min_samples_leaf": 50, "max_features": "sqrt",
                      "max_samples": 0.5},
    "xgboost": {"n_estimators": 3000, "learning_rate": 0.05, "max_depth": 6, "min_child_weight": 10,
                "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0, "early_stopping_rounds": 100},
}
PERM_SAMPLE = 100_000         # строк отложенной выборки для permutation importance
PERM_REPEATS = 3

# ── PA-S3 · цена ошибки (допущения, зафиксированы до расчёта; чувствительность — в отчёте) ──
ARPPU_30 = 129.1              # выручка за 30 дней на платящего, база PA-S1 §4.3, ден. ед.
SAVED_MONTHS = 6              # сколько месяцев в среднем платит «спасённый» (≈ половина времени жизни 12,6 мес., PA-S1 §6.3)
OFFER_DISCOUNT = 0.30         # предложение кампании: скидка 30 % на следующий месяц
CONTACT_COST = 1.0            # пуш / e-mail / SMS, ден. ед. на контакт
SAVE_RATE = 0.15              # доля тех, кто ушёл бы, но остаётся благодаря кампании (напоминание без скидки в PA-S2 ≈ 7–10 %)
SENS_SAVE_RATES = [0.05, 0.10, 0.15, 0.25]
SENS_SAVED_MONTHS = [3, 6, 12]
BUDGET_SHARE = 0.10           # альтернативный порог «по бюджету»: контактируем 10 % пользователей с окончанием в месяце

# ── PA-S3 · прогноз ──
FC_HOLDOUT_START = "2017-01-01"   # отложенный период прогноза: последний квартал данных (90 дней, 3 месяца)
FC_FUTURE_DAYS = 91               # прогноз вперёд после конца данных: апрель–июнь 2017 г.
FC_FUTURE_MONTHS = 3
FC_MA_DAYS = 28                   # скользящее среднее для DAU, дней
FC_MA_MONTHS = 3                  # скользящее среднее для EPS, месяцев
FC_INTERVAL = 0.90                # ширина интервала Prophet
FC_COUNTRY = "TW"                 # праздники Тайваня (основной рынок KKBox), включая Лунный Новый год
EPS_FROM = PLOT_FROM              # EPS считается с апреля 2015 г. (раньше — левое цензурирование, PA-S1 §2.2.5)
EPS_ROLL_ORIGINS = 6              # бэктест EPS со скользящим началом: 6 точек старта, горизонт до 3 месяцев


@dataclass(frozen=True)
class Settings:
    data_mode: str
    sample_pct: int
    memory_limit: str
    threads: int
    fake_users: int
    root: Path = ROOT
    raw: Path = field(init=False)
    proc: Path = field(init=False)
    tmp: Path = field(init=False)
    reports: Path = field(init=False)
    s3: Path = field(init=False)

    def __post_init__(self):
        object.__setattr__(self, "raw", ROOT / ("data/raw" if self.data_mode == "kkbox" else "data/fake/raw"))
        object.__setattr__(self, "proc", ROOT / "data" / "processed" / f"{self.data_mode}_p{self.sample_pct}")
        tmp = param("KKBOX_TMP_DIR", "")              # в Docker — папка внутри контейнера (быстрее смонтированного диска)
        object.__setattr__(self, "tmp", Path(tmp) if tmp else ROOT / "data" / "tmp")
        object.__setattr__(self, "reports", ROOT / "reports")
        object.__setattr__(self, "s3", self.proc / "s3")

    @property
    def tag(self) -> str:
        return f"{self.data_mode}_p{self.sample_pct}"

    @property
    def scale(self) -> float:
        return 100 / self.sample_pct


def settings() -> Settings:
    mode = param("KKBOX_DATA", "kkbox").lower()
    pct = int(param("KKBOX_SAMPLE_PCT", "100"))
    if mode not in {"kkbox", "fake"}:
        raise ValueError(f"KKBOX_DATA должен быть kkbox или fake, сейчас: {mode!r}")
    if not 1 <= pct <= 100:
        raise ValueError(f"KKBOX_SAMPLE_PCT должен быть от 1 до 100, сейчас: {pct}")
    return Settings(data_mode=mode, sample_pct=pct,
                    memory_limit=param("KKBOX_MEMORY_LIMIT", "6GB"),
                    threads=int(param("KKBOX_THREADS", str(os.cpu_count() or 4))),
                    fake_users=int(param("KKBOX_FAKE_USERS", "5000")))   # как у scripts/make_fake_data.py по умолчанию


def cost_model(save_rate: float = SAVE_RATE, saved_months: float = SAVED_MONTHS) -> dict:
    """Цена ошибок модели оттока в ден. ед. валовой прибыли.

    Сохранённый подписчик приносит V = ARPPU · маржа · месяцы. Кампания — скидка D на следующий месяц и контакт C.
    Скидка считается потерей целиком (консервативно: роялти могут не уменьшаться вместе с ценой).
    • ложное срабатывание (FP): пользователь продлил бы и так — теряем D + C;
    • верное срабатывание (TP): с вероятностью r он остаётся → r·(V − D), иначе потеряли контакт → (1 − r)·C;
    • пропуск (FN): упущенная ожидаемая прибыль = выгода от TP; сам ушедший стоит V, но вернуть его можно лишь с вероятностью r.
    """
    value = ARPPU_30 * GROSS_MARGIN * saved_months
    discount = OFFER_DISCOUNT * ARPPU_30
    fp_cost = discount + CONTACT_COST
    tp_gain = save_rate * (value - discount) - (1 - save_rate) * CONTACT_COST
    return {"save_rate": save_rate, "saved_months": saved_months, "value_saved": value, "discount": discount,
            "contact_cost": CONTACT_COST, "fp_cost": fp_cost, "tp_gain": tp_gain, "fn_cost": tp_gain,
            "bayes_threshold": fp_cost / (fp_cost + tp_gain) if tp_gain > 0 else 1.0}
