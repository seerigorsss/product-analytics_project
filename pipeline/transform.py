"""Этап transform: очистка на дату, признаки для модели оттока и ряды метрик для прогноза.

Правила очистки PA-S1 (§2.2.4, §2.2.6) здесь применяются «на дату»: какие аккаунты считать техническими (T1/T2)
и какая цена считается выбросом (> 5 медиан), решается только по истории, доступной к этой дате.
  • набор признаков со срезом T — технические аккаунты по логам до T, медиана цены по транзакциям до T;
  • ряды DAU и EPS — каждый месяц так, как его посчитали бы при закрытии месяца: технические аккаунты по логам
    до 1-го числа следующего месяца. Ряд для прогноза не знает о флагах, поставленных позже.
Флаги по всей истории (как в PA-S1) считаются только для сверки с PA-S1.

Выходы (data/processed/<режим>/s3/transform/):
  bad_monthly.parquet     кандидаты в технические аккаунты: дни, невозможные и круглосуточные дни по месяцам
  bad_asof.parquet        технические аккаунты на каждую дату-отсечку (1-е числа месяцев окна + день после конца)
  tx_base.parquet         транзакции: без дублей, в окне, с флагом valid_period (выбросы и аккаунты — на дату)
  members_base.parquet    профили после очистки полей (PA-S1 §2.2.6)
  features_<месяц>.parquet       признаки на дату среза + официальная метка оттока
  features_<месяц>_rule.parquet  признаки + метка по правилу оттока PA-S1, известная к дате known_by (лаг меток)
  dau.parquet             DAU по дням окна; для базовых месяцев — ещё и с флагами по всей истории (сверка с PA-S1)
  monthly.parquet         по месяцам: платящие, EPS (North Star), MAU; для базовых месяцев — сверка с PA-S1
  feature_spec.json       список признаков, их тип и описание

Защита от утечки: для набора меток месяца M дата среза T — первое число M. Все признаки и правила очистки
считаются только по транзакциям с transaction_date < T и логам с log_date < T. Метка (нет новой подписки
30 дней после окончания в месяце M) становится известна не раньше T + 30 дней, а целиком — к концу месяца M + 1.
"""
from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from .common import connect, log, write_json, write_parquet
from .config import (ACTIVITY_LOOKBACK, BASE_MONTHS, CHURN_WINDOW, EARLY_RENEWAL, END, ENGAGED_DAYS, LABEL_SETS,
                     MONTHS, RULE_LABEL_SETS, SECS_PER_DAY, START, Settings)

FULL_CUTOFF = str((pd.Timestamp(END) + pd.Timedelta(days=1)).date())   # «вся история»: день после конца окна
# даты-отсечки для флагов на дату: 1-е число каждого месяца окна (срезы и закрытие предыдущего месяца) и FULL_CUTOFF
CUTOFFS = sorted({str(p.start_time.date()) for p in pd.period_range(START, END, freq="M")} | {FULL_CUTOFF})


def month_close(month: str) -> str:
    """Отсечка, с которой считается месяц ряда: 1-е число следующего месяца."""
    return str((pd.Period(month, "M") + 1).start_time.date())

# признак: (группа, тип, описание). Типы: num — число, skew — число с тяжёлым хвостом (для LogReg — log1p),
# bin — 0/1, cat — категория (one-hot в этапе model по категориям обучающего месяца)
FEATURES = {
    # подписка и платежи (транзакции до среза)
    "has_tx_history":        ("подписка", "bin",  "есть транзакции до среза"),
    "days_to_expire":        ("подписка", "num",  "дней от среза до окончания оплаченного периода (по действующим транзакциям)"),
    "last_auto_renew":       ("подписка", "bin",  "последняя транзакция с автопродлением"),
    "last_is_cancel":        ("подписка", "bin",  "последняя транзакция — отмена"),
    "cancel_30d":            ("подписка", "bin",  "была отмена за 30 дней до среза"),
    "n_cancel_90d":          ("подписка", "skew", "отмен за 90 дней"),
    "n_cancel_all":          ("подписка", "skew", "отмен за всю историю"),
    "last_plan_days":        ("подписка", "skew", "длительность плана в последней транзакции, дней"),
    "last_paid":             ("подписка", "skew", "оплачено в последней транзакции"),
    "last_discount":         ("подписка", "skew", "скидка в последней транзакции: прайс − оплачено"),
    "last_is_free":          ("подписка", "bin",  "последняя транзакция бесплатная (промо)"),
    "last_method":           ("подписка", "cat",  "способ оплаты в последней транзакции"),
    "auto_share":            ("подписка", "num",  "доля транзакций с автопродлением"),
    "n_tx_all":              ("подписка", "skew", "транзакций за всю историю"),
    "n_tx_90d":              ("подписка", "skew", "транзакций за 90 дней"),
    "days_since_last_tx":    ("подписка", "skew", "дней с последней транзакции"),
    "tenure_tx_days":        ("подписка", "skew", "дней с первой транзакции в окне (стаж подписчика)"),
    "n_plans":               ("подписка", "skew", "разных длительностей плана"),
    "n_methods":             ("подписка", "skew", "разных способов оплаты"),
    "n_free":                ("подписка", "skew", "бесплатных периодов"),
    "price_30d_avg":         ("подписка", "num",  "средняя цена 30 дней в оплаченных транзакциях"),
    "paid_365d":             ("подписка", "skew", "оплачено за 365 дней"),
    "n_expiries_past":       ("подписка", "skew", "прошлых окончаний периода с известным исходом"),
    "n_churn_past":          ("подписка", "skew", "прошлых оттоков по правилу PA-S1"),
    "past_churn_share":      ("подписка", "num",  "доля прошлых окончаний, закончившихся оттоком"),
    # прослушивания (логи до среза)
    "active_7d":             ("активность", "num",  "активных дней за 7 дней"),
    "active_14d":            ("активность", "num",  "активных дней за 14 дней"),
    "active_30d":            ("активность", "num",  "активных дней за 30 дней"),
    "active_90d":            ("активность", "num",  "активных дней за 90 дней"),
    "active_180d":           ("активность", "num",  "активных дней за 180 дней"),
    "days_since_active":     ("активность", "skew", "дней с последнего прослушивания (181 — не слушал полгода)"),
    "active_trend_14d":      ("активность", "num",  "активных дней: последние 14 минус предыдущие 14"),
    "secs_30d":              ("активность", "skew", "секунд прослушивания за 30 дней"),
    "secs_log_ratio_30d":    ("активность", "num",  "ln(секунды за 30 дней / секунды за предыдущие 30), сглажено на 1 час"),
    "plays_30d":             ("активность", "skew", "треков за 30 дней"),
    "minutes_per_day_30d":   ("активность", "skew", "минут на активный день за 30 дней"),
    "completion_30d":        ("активность", "num",  "доля дослушанных треков (≥ 98,5 %) за 30 дней"),
    "skip_share_30d":        ("активность", "num",  "доля треков, прослушанных меньше чем на 25 %, за 30 дней"),
    "unique_share_30d":      ("активность", "num",  "доля уникальных треков за 30 дней"),
    "engaged_last_month":    ("активность", "bin",  f"≥ {ENGAGED_DAYS} активных дней за 30 дней (критерий EPS)"),
    # профиль
    "has_profile":           ("профиль", "bin",  "есть профиль в members"),
    "age":                   ("профиль", "num",  "возраст (10–80, иначе пусто)"),
    "reg_days":              ("профиль", "skew", "дней с регистрации"),
    "city":                  ("профиль", "cat",  "город (код)"),
    "registered_via":        ("профиль", "cat",  "канал регистрации (код)"),
    "gender":                ("профиль", "cat",  "пол"),
}


def params(cfg: Settings) -> dict:
    return {"label_sets": LABEL_SETS, "rule_label_sets": RULE_LABEL_SETS, "lookback": ACTIVITY_LOOKBACK,
            "features": list(FEATURES), "churn_window": CHURN_WINDOW, "early_renewal": EARLY_RENEWAL,
            "engaged_days": ENGAGED_DAYS, "cleaning": "as-of", "cutoffs": CUTOFFS}


def daily_parts(cfg: Settings, months: list[str]) -> str:
    paths = [(cfg.proc / "user_daily" / f"ym={m}").as_posix() for m in months
             if (cfg.proc / "user_daily" / f"ym={m}").is_dir()]
    if not paths:
        return "(SELECT * FROM user_daily_raw WHERE false)"
    return "read_parquet([" + ", ".join(f"'{p}/*.parquet'" for p in paths) + "], hive_partitioning = false)"


def daily_sql(source: str, cutoff: str) -> str:
    """Чистые активные дни (PA-S1 §2.2.6): в окне, хотя бы 1 трек, без технических аккаунтов на дату cutoff."""
    return f"""
        SELECT d.uid, d.log_date, d.num_25, d.num_50, d.num_75, d.num_985, d.num_100, d.num_unq, d.total_secs,
               d.num_25 + d.num_50 + d.num_75 + d.num_985 + d.num_100 AS plays
        FROM {source} d
        WHERE d.log_date BETWEEN DATE '{START}' AND DATE '{END}'
          AND d.num_25 + d.num_50 + d.num_75 + d.num_985 + d.num_100 >= 1
          AND NOT EXISTS (SELECT 1 FROM bad_asof b WHERE b.cutoff = DATE '{cutoff}' AND b.uid = d.uid)"""


def bad_at(cutoff: str) -> str:
    """Технические аккаунты, известные к дате cutoff (только по логам до неё)."""
    return f"(SELECT uid FROM bad_asof WHERE cutoff = DATE '{cutoff}')"


def amount_median(con: duckdb.DuckDBPyConnection, cutoff: str) -> float | None:
    """Медиана цены за 30 дней по оплаченным транзакциям до даты cutoff (база правила amount_outlier)."""
    return con.execute(f"""
        SELECT median(actual_amount_paid * 30.0 / payment_plan_days) FROM tx_base
        WHERE transaction_date < DATE '{cutoff}' AND is_cancel = 0 AND actual_amount_paid > 0
          AND payment_plan_days > 0""").fetchone()[0]


def outlier_sql(median: float | None, alias: str = "x") -> str:
    """amount_outlier на дату: цена за 30 дней > 5 медиан, медиана — по истории до этой даты."""
    if median is None:
        return "false"
    return (f"COALESCE({alias}.payment_plan_days > 0 "
            f"AND {alias}.actual_amount_paid * 30.0 / {alias}.payment_plan_days > 5 * {float(median)!r}, false)")


def build_clean(con: duckdb.DuckDBPyConnection, cfg: Settings, out_dir: Path) -> dict:
    P = cfg.proc.as_posix()
    con.execute(f"CREATE OR REPLACE VIEW members_raw AS SELECT * FROM read_parquet('{P}/members.parquet')")
    con.execute(f"CREATE OR REPLACE VIEW transactions_raw AS SELECT * FROM read_parquet('{P}/transactions.parquet')")
    con.execute(f"CREATE OR REPLACE VIEW labels AS SELECT * FROM read_parquet('{P}/labels.parquet')")
    con.execute(f"CREATE OR REPLACE VIEW user_daily_raw AS SELECT * FROM read_parquet('{P}/user_daily/*/*.parquet', hive_partitioning = false)")

    # Технические аккаунты — правила T1/T2 PA-S1 §2.2.4, но НА ДАТУ: флаг на отсечку c ставится только по логам до c.
    #  T1: ≥ 5 дней с некорректными секундами и они ≥ половины всех дней пользователя;
    #  T2: ≥ 7 дней с прослушиванием ≥ 23 ч.
    # Счётчики накопительные, поэтому достаточно помесячных сумм. Считаем их только для кандидатов — пользователей,
    # которые достигают порогов хотя бы по всей истории (если не достигают по всей, то не достигнут и на любую дату):
    # это вычислительное сокращение, а не флаг.
    con.execute(f"""
    CREATE OR REPLACE TEMP TABLE bad_candidates AS
    SELECT uid
    FROM user_daily_raw
    WHERE n_bad_secs > 0 OR total_secs >= {SECS_PER_DAY - 3600}
    GROUP BY uid
    HAVING COUNT(*) FILTER (WHERE n_bad_secs > 0 OR total_secs > {SECS_PER_DAY}) >= 5
        OR COUNT(*) FILTER (WHERE total_secs >= {SECS_PER_DAY - 3600}) >= 7""")
    con.execute(f"""
    CREATE OR REPLACE TABLE bad_monthly AS
    SELECT uid, CAST(date_trunc('month', log_date) AS DATE)                    AS month_start,
           COUNT(*)                                                           AS n_days,
           COUNT(*) FILTER (WHERE n_bad_secs > 0 OR total_secs > {SECS_PER_DAY}) AS impossible_days,
           COUNT(*) FILTER (WHERE total_secs >= {SECS_PER_DAY - 3600})           AS nonstop_days
    FROM user_daily_raw
    WHERE uid IN (SELECT uid FROM bad_candidates)
    GROUP BY ALL""")
    cut_values = ", ".join(f"(DATE '{c}')" for c in CUTOFFS)
    con.execute(f"""
    CREATE OR REPLACE TABLE bad_asof AS
    WITH c AS (SELECT * FROM (VALUES {cut_values}) AS v(cutoff)),
    agg AS (
        SELECT c.cutoff, b.uid, SUM(b.n_days) AS n_days, SUM(b.impossible_days) AS impossible_days,
               SUM(b.nonstop_days) AS nonstop_days
        FROM c JOIN bad_monthly b ON b.month_start < c.cutoff
        GROUP BY ALL)
    SELECT cutoff, uid, n_days, impossible_days, nonstop_days,
           CASE WHEN impossible_days >= 5 AND impossible_days >= 0.5 * n_days THEN 'T1' ELSE 'T2' END AS reason
    FROM agg
    WHERE (impossible_days >= 5 AND impossible_days >= 0.5 * n_days) OR nonstop_days >= 7""")

    # Профили и транзакции — построчные правила PA-S1 §2.2.6 (дубли, окно, valid_period, некорректные поля).
    # Технические аккаунты и выбросы цены здесь НЕ исключаются: они зависят от даты и применяются при расчёте.
    con.execute(f"""
    CREATE OR REPLACE TABLE members_base AS
    SELECT m.uid, m.city,
           CASE WHEN m.bd BETWEEN 10 AND 80 THEN m.bd END AS age,
           COALESCE(m.gender, 'unknown') AS gender,
           m.registered_via,
           CASE WHEN m.registration_date BETWEEN DATE '2004-01-01' AND DATE '{END}' THEN m.registration_date END AS registration_date
    FROM members_raw m
    QUALIFY row_number() OVER (PARTITION BY m.uid ORDER BY m.registration_date) = 1""")
    con.execute(f"""
    CREATE OR REPLACE TABLE tx_base AS
    WITH t AS (SELECT DISTINCT * EXCLUDE (src) FROM transactions_raw)
    SELECT t.*,
           COALESCE(t.is_cancel = 0 AND t.payment_plan_days > 0 AND t.expire_date >= t.transaction_date
                    AND t.expire_date <= t.transaction_date + 800, false) AS valid_period
    FROM t
    WHERE t.transaction_date BETWEEN DATE '{START}' AND DATE '{END}'""")
    sizes = {}
    for name in ("bad_monthly", "bad_asof", "members_base", "tx_base"):
        path = (out_dir / f"{name}.parquet").as_posix()
        con.execute(f"COPY {name} TO '{path}' (FORMAT parquet, COMPRESSION zstd)")
        sizes[name] = con.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0]
        # дальше читаем из Parquet: в памяти не держим ~23 млн транзакций
        con.execute(f"DROP TABLE {name}")
        con.execute(f"CREATE VIEW {name} AS SELECT * FROM read_parquet('{path}')")

    # Как правила очистки зависят от даты: число технических аккаунтов и медиана цены на каждую отсечку
    bad_by_cutoff = dict(con.execute("SELECT CAST(cutoff AS VARCHAR), COUNT(*) FROM bad_asof GROUP BY 1").fetchall())
    asof = {c: {"bad_users": int(bad_by_cutoff.get(c, 0)), "amount_median": amount_median(con, c)}
            for c in sorted({*(v["snapshot"] for v in LABEL_SETS.values()),
                             *(v["snapshot"] for v in RULE_LABEL_SETS.values()), FULL_CUTOFF})}
    log(f"transform: очистка на дату — технических аккаунтов по всей истории {asof[FULL_CUTOFF]['bad_users']}, "
        + ", ".join(f"на {c} — {v['bad_users']}" for c, v in asof.items() if c != FULL_CUTOFF)
        + f"; транзакций {sizes['tx_base']:,}")
    return {"rows": sizes, "full_cutoff": FULL_CUTOFF, "asof": asof}


def official_labels_sql(month: str) -> str:
    return f"SELECT uid, is_churn FROM labels WHERE label_month = '{month}'"


def rule_labels_sql(month: str, known_by: str) -> str:
    """Метки по правилу оттока PA-S1 (§3) для окончаний в месяце month, исход которых известен к дате known_by.

    Используются только транзакции до known_by. Окончание периода — по действующим транзакциям (накопленный максимум
    дат окончания), отток — нет новой действующей транзакции 30 дней. Берём окончания с eff_expire + 30 < known_by,
    у пользователя — последнее такое окончание в месяце (как в сверке PA-S1 §3.3)."""
    period = pd.Period(month, "M")
    first, last = period.start_time.date(), period.end_time.date()
    return f"""
    WITH t AS (
        SELECT uid, transaction_date, expire_date FROM tx_base
        WHERE valid_period AND transaction_date < DATE '{known_by}'
    ), w AS (
        SELECT uid,
               MAX(expire_date) OVER (PARTITION BY uid ORDER BY transaction_date, expire_date
                                      ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS eff_expire,
               LEAD(transaction_date) OVER (PARTITION BY uid ORDER BY transaction_date, expire_date) AS next_tx_date
        FROM t
    ), ev AS (
        SELECT uid, eff_expire, (next_tx_date IS NULL OR next_tx_date > eff_expire + {CHURN_WINDOW}) AS churned
        FROM w
        WHERE next_tx_date IS NULL OR next_tx_date >= eff_expire - {EARLY_RENEWAL}
    )
    SELECT uid, arg_max(CAST(churned AS INTEGER), eff_expire) AS is_churn
    FROM ev
    WHERE eff_expire BETWEEN DATE '{first}' AND DATE '{last}'
      AND eff_expire + {CHURN_WINDOW} < DATE '{known_by}'
    GROUP BY uid"""


def build_features(con: duckdb.DuckDBPyConnection, cfg: Settings, month: str, snapshot: str,
                   labels_sql: str) -> tuple[pd.DataFrame, dict]:
    T = f"DATE '{snapshot}'"
    snap = pd.Timestamp(snapshot)
    log_months = [str(p) for p in pd.period_range(snap - pd.Timedelta(days=ACTIVITY_LOOKBACK), snap - pd.Timedelta(days=1), freq="M")]
    med_t = amount_median(con, snapshot)              # медиана цены по транзакциям до среза
    med_full = amount_median(con, FULL_CUTOFF)        # то же по всей истории — только для диагностики
    # метка: пользователи набора без технических аккаунтов, известных к срезу
    con.execute(f"CREATE OR REPLACE TEMP TABLE lab_all AS {labels_sql}")
    con.execute(f"""
    CREATE OR REPLACE TEMP TABLE lab AS
    SELECT l.uid, l.is_churn FROM lab_all l WHERE l.uid NOT IN {bad_at(snapshot)}""")
    con.execute(f"""
    CREATE OR REPLACE TEMP TABLE t AS
    SELECT x.*, {outlier_sql(med_t)} AS amount_outlier, {outlier_sql(med_full)} AS amount_outlier_full
    FROM tx_base x WHERE x.transaction_date < {T} AND x.uid IN (SELECT uid FROM lab)""")
    # что изменила очистка на дату по сравнению с флагами по всей истории
    diag = con.execute(f"""
    SELECT (SELECT COUNT(*) FROM lab_all WHERE uid IN {bad_at(snapshot)})                          AS excluded_asof,
           (SELECT COUNT(*) FROM lab_all WHERE uid IN {bad_at(FULL_CUTOFF)})                      AS excluded_full,
           (SELECT COUNT(*) FROM lab WHERE uid IN {bad_at(FULL_CUTOFF)})                         AS kept_flagged_later,
           (SELECT COUNT(*) FROM t WHERE amount_outlier)                                          AS outliers_asof,
           (SELECT COUNT(*) FROM t WHERE amount_outlier_full)                                     AS outliers_full,
           (SELECT COUNT(*) FROM t WHERE amount_outlier <> amount_outlier_full)                   AS outliers_changed
    """).df().iloc[0].to_dict()
    diag = {k: int(v) for k, v in diag.items()} | {"amount_median_asof": med_t, "amount_median_full": med_full}
    df = con.execute(f"""
    WITH last_tx AS (
        SELECT uid, is_auto_renew AS last_auto_renew, is_cancel AS last_is_cancel,
               payment_plan_days AS last_plan_days, actual_amount_paid AS last_paid,
               GREATEST(plan_list_price - actual_amount_paid, 0) AS last_discount,
               CAST(actual_amount_paid = 0 AND is_cancel = 0 AS INTEGER) AS last_is_free,
               payment_method_id AS last_method
        FROM t
        QUALIFY row_number() OVER (PARTITION BY uid ORDER BY transaction_date DESC, expire_date DESC NULLS LAST,
                                   is_cancel DESC, actual_amount_paid DESC, payment_plan_days DESC,
                                   payment_method_id DESC) = 1
    ), tx_agg AS (
        SELECT uid,
               COUNT(*)                                                                   AS n_tx_all,
               COUNT(*) FILTER (WHERE transaction_date >= {T} - 90)                       AS n_tx_90d,
               SUM(is_cancel)                                                             AS n_cancel_all,
               COUNT(*) FILTER (WHERE is_cancel = 1 AND transaction_date >= {T} - 90)     AS n_cancel_90d,
               MAX(CASE WHEN is_cancel = 1 AND transaction_date >= {T} - 30 THEN 1 ELSE 0 END) AS cancel_30d,
               date_diff('day', MIN(transaction_date), {T})                               AS tenure_tx_days,
               date_diff('day', MAX(transaction_date), {T})                               AS days_since_last_tx,
               AVG(is_auto_renew) FILTER (WHERE valid_period)                             AS auto_share,
               COUNT(DISTINCT payment_plan_days) FILTER (WHERE valid_period)              AS n_plans,
               COUNT(DISTINCT payment_method_id)                                          AS n_methods,
               COUNT(*) FILTER (WHERE valid_period AND actual_amount_paid = 0)            AS n_free,
               AVG(actual_amount_paid * 30.0 / payment_plan_days)
                   FILTER (WHERE valid_period AND actual_amount_paid > 0 AND NOT amount_outlier) AS price_30d_avg,
               COALESCE(SUM(actual_amount_paid) FILTER (WHERE valid_period AND NOT amount_outlier
                                                        AND transaction_date >= {T} - 365), 0) AS paid_365d,
               MAX(expire_date) FILTER (WHERE valid_period)                               AS last_valid_expire
        FROM t GROUP BY uid
    ), ev AS (   -- окончания периодов по правилу PA-S1, только по транзакциям до среза
        SELECT uid, eff_expire, next_tx_date
        FROM (SELECT uid,
                     MAX(expire_date) OVER (PARTITION BY uid ORDER BY transaction_date, expire_date
                                            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS eff_expire,
                     LEAD(transaction_date) OVER (PARTITION BY uid ORDER BY transaction_date, expire_date) AS next_tx_date
              FROM t WHERE valid_period)
        WHERE next_tx_date IS NULL OR next_tx_date >= eff_expire - {EARLY_RENEWAL}
    ), ev_agg AS (   -- исход известен до среза: окончание + 30 дней < T
        SELECT uid,
               COUNT(*) FILTER (WHERE eff_expire + {CHURN_WINDOW} < {T})                  AS n_expiries_past,
               COUNT(*) FILTER (WHERE eff_expire + {CHURN_WINDOW} < {T}
                                AND (next_tx_date IS NULL OR next_tx_date > eff_expire + {CHURN_WINDOW})) AS n_churn_past
        FROM ev GROUP BY uid
    ), d AS (
        SELECT uid, log_date, plays, num_25, num_985 + num_100 AS completed, num_unq, total_secs
        FROM ({daily_sql(daily_parts(cfg, log_months), snapshot)})
        WHERE log_date BETWEEN {T} - {ACTIVITY_LOOKBACK} AND {T} - 1 AND uid IN (SELECT uid FROM lab)
    ), act AS (
        SELECT uid,
               COUNT(*) FILTER (WHERE log_date >= {T} - 7)                      AS active_7d,
               COUNT(*) FILTER (WHERE log_date >= {T} - 14)                     AS active_14d,
               COUNT(*) FILTER (WHERE log_date >= {T} - 30)                     AS active_30d,
               COUNT(*) FILTER (WHERE log_date >= {T} - 90)                     AS active_90d,
               COUNT(*)                                                         AS active_180d,
               COUNT(*) FILTER (WHERE log_date BETWEEN {T} - 28 AND {T} - 15)   AS active_prev14,
               SUM(total_secs) FILTER (WHERE log_date >= {T} - 30)              AS secs_30d,
               SUM(total_secs) FILTER (WHERE log_date BETWEEN {T} - 60 AND {T} - 31) AS secs_prev30,
               SUM(plays) FILTER (WHERE log_date >= {T} - 30)                   AS plays_30d,
               SUM(completed) FILTER (WHERE log_date >= {T} - 30)               AS completed_30d,
               SUM(num_25) FILTER (WHERE log_date >= {T} - 30)                  AS skips_30d,
               SUM(num_unq) FILTER (WHERE log_date >= {T} - 30)                 AS unq_30d,
               date_diff('day', MAX(log_date), {T})                             AS days_since_active
        FROM d GROUP BY uid
    )
    SELECT lab.uid, CAST(lab.is_churn AS INTEGER) AS y, '{month}' AS label_month, DATE '{snapshot}' AS snapshot,
           CAST(tx_agg.uid IS NOT NULL AS INTEGER)                              AS has_tx_history,
           date_diff('day', {T}, tx_agg.last_valid_expire)                      AS days_to_expire,
           last_tx.last_auto_renew, last_tx.last_is_cancel,
           COALESCE(tx_agg.cancel_30d, 0)                                       AS cancel_30d,
           COALESCE(tx_agg.n_cancel_90d, 0)                                     AS n_cancel_90d,
           COALESCE(tx_agg.n_cancel_all, 0)                                     AS n_cancel_all,
           last_tx.last_plan_days, last_tx.last_paid, last_tx.last_discount, last_tx.last_is_free,
           last_tx.last_method,
           tx_agg.auto_share,
           COALESCE(tx_agg.n_tx_all, 0)                                         AS n_tx_all,
           COALESCE(tx_agg.n_tx_90d, 0)                                         AS n_tx_90d,
           tx_agg.days_since_last_tx, tx_agg.tenure_tx_days,
           COALESCE(tx_agg.n_plans, 0)                                          AS n_plans,
           COALESCE(tx_agg.n_methods, 0)                                        AS n_methods,
           COALESCE(tx_agg.n_free, 0)                                           AS n_free,
           tx_agg.price_30d_avg,
           COALESCE(tx_agg.paid_365d, 0)                                        AS paid_365d,
           COALESCE(ev_agg.n_expiries_past, 0)                                  AS n_expiries_past,
           COALESCE(ev_agg.n_churn_past, 0)                                     AS n_churn_past,
           ev_agg.n_churn_past * 1.0 / NULLIF(ev_agg.n_expiries_past, 0)        AS past_churn_share,
           COALESCE(act.active_7d, 0)                                           AS active_7d,
           COALESCE(act.active_14d, 0)                                          AS active_14d,
           COALESCE(act.active_30d, 0)                                          AS active_30d,
           COALESCE(act.active_90d, 0)                                          AS active_90d,
           COALESCE(act.active_180d, 0)                                         AS active_180d,
           COALESCE(act.days_since_active, {ACTIVITY_LOOKBACK + 1})             AS days_since_active,
           COALESCE(act.active_14d, 0) - COALESCE(act.active_prev14, 0)         AS active_trend_14d,
           COALESCE(act.secs_30d, 0)                                            AS secs_30d,
           ln((COALESCE(act.secs_30d, 0) + 3600) / (COALESCE(act.secs_prev30, 0) + 3600)) AS secs_log_ratio_30d,
           COALESCE(act.plays_30d, 0)                                           AS plays_30d,
           act.secs_30d / NULLIF(act.active_30d, 0) / 60                        AS minutes_per_day_30d,
           act.completed_30d * 1.0 / NULLIF(act.plays_30d, 0)                   AS completion_30d,
           act.skips_30d * 1.0 / NULLIF(act.plays_30d, 0)                       AS skip_share_30d,
           act.unq_30d * 1.0 / NULLIF(act.plays_30d, 0)                         AS unique_share_30d,
           CAST(COALESCE(act.active_30d, 0) >= {ENGAGED_DAYS} AS INTEGER)       AS engaged_last_month,
           CAST(m.uid IS NOT NULL AS INTEGER)                                   AS has_profile,
           m.age,
           CASE WHEN m.registration_date <= {T} THEN date_diff('day', m.registration_date, {T}) END AS reg_days,
           m.city, m.registered_via,
           CASE WHEN m.uid IS NULL THEN 'no_profile' ELSE m.gender END          AS gender
    FROM lab
    LEFT JOIN last_tx USING (uid)
    LEFT JOIN tx_agg USING (uid)
    LEFT JOIN ev_agg USING (uid)
    LEFT JOIN act USING (uid)
    LEFT JOIN members_base m USING (uid)
    ORDER BY lab.uid
    """).df()
    return df, diag


def month_stats(con: duckdb.DuckDBPyConnection, cfg: Settings, month: str, cutoff: str) -> tuple[pd.DataFrame, tuple]:
    """DAU по дням месяца и месячные показатели (платящие, EPS, активные дни на платящего, MAU)
    без технических аккаунтов, известных к дате cutoff."""
    src = daily_sql(daily_parts(cfg, [month]), cutoff)
    dau = con.execute(f"SELECT log_date, COUNT(*) AS dau FROM ({src}) GROUP BY 1").df()
    row = con.execute(f"""
    WITH cov AS (
        SELECT DISTINCT uid FROM tx_base
        WHERE valid_period AND actual_amount_paid > 0
          AND uid NOT IN {bad_at(cutoff)}
          AND DATE '{month}-01' BETWEEN CAST(date_trunc('month', transaction_date) AS DATE)
                                  AND CAST(date_trunc('month', LEAST(expire_date, DATE '{END}')) AS DATE)
    ), act AS (SELECT uid, COUNT(*) AS active_days FROM ({src}) GROUP BY uid)
    SELECT (SELECT COUNT(*) FROM cov)                                                         AS paying,
           (SELECT COUNT(*) FROM cov LEFT JOIN act USING (uid) WHERE COALESCE(act.active_days, 0) >= {ENGAGED_DAYS}) AS eps,
           (SELECT AVG(COALESCE(act.active_days, 0)) FROM cov LEFT JOIN act USING (uid))      AS active_days_per_payer,
           (SELECT COUNT(*) FROM act)                                                         AS mau
    """).fetchone()
    return dau, row


def build_series(con: duckdb.DuckDBPyConnection, cfg: Settings) -> tuple[pd.DataFrame, pd.DataFrame]:
    """DAU по дням и месячные ряды (платящие, EPS, MAU) — определения PA-S1 §3, очистка на закрытие месяца.

    Для базовых месяцев PA-S1 дополнительно считаются те же показатели с флагами по всей истории — так, как их
    посчитал PA-S1. Это колонки *_s1def: по ним сверка с PA-S1 должна сходиться до единицы."""
    dau_parts, monthly = [], []
    for m in MONTHS:
        dau_m, row = month_stats(con, cfg, m, month_close(m))
        if m in BASE_MONTHS:
            dau_full, row_full = month_stats(con, cfg, m, FULL_CUTOFF)
            dau_m = dau_m.merge(dau_full.rename(columns={"dau": "dau_s1def"}), on="log_date", how="outer")
        else:
            row_full = (None,) * 4
        dau_parts.append(dau_m)
        monthly.append((pd.Timestamp(f"{m}-01"), *row, row_full[0], row_full[1]))
    dau = pd.concat(dau_parts, ignore_index=True).sort_values("log_date").reset_index(drop=True)
    dau["log_date"] = pd.to_datetime(dau["log_date"])
    full = pd.DataFrame({"log_date": pd.date_range(START, END, freq="D")})
    dau = full.merge(dau, on="log_date", how="left")    # дни без записей остаются пустыми — видно в validate/отчёте
    monthly = pd.DataFrame(monthly, columns=["month_start", "paying", "eps", "active_days_per_payer", "mau",
                                             "paying_s1def", "eps_s1def"])
    return dau, monthly


def rule_vs_official(con: duckdb.DuckDBPyConnection, month: str) -> dict | None:
    """Согласие меток по правилу PA-S1 (временная таблица lab_all последнего набора) с официальными за тот же месяц."""
    if not con.execute(f"SELECT COUNT(*) FROM labels WHERE label_month = '{month}'").fetchone()[0]:
        return None
    r = con.execute(f"""
    SELECT COUNT(*) AS n,
           AVG(CAST(o.is_churn = r.is_churn AS DOUBLE))                         AS agreement,
           AVG(CAST(o.is_churn AS DOUBLE))                                      AS churn_official,
           AVG(CAST(r.is_churn AS DOUBLE))                                      AS churn_rule,
           SUM(o.is_churn * r.is_churn) * 1.0 / NULLIF(SUM(o.is_churn), 0)      AS recall,
           SUM(o.is_churn * r.is_churn) * 1.0 / NULLIF(SUM(r.is_churn), 0)      AS precision,
           (SELECT COUNT(*) FROM labels WHERE label_month = '{month}')          AS n_official
    FROM ({official_labels_sql(month)}) o JOIN lab_all r USING (uid)""").df()
    out = r.iloc[0].to_dict()
    out["coverage"] = out["n"] / out["n_official"] if out["n_official"] else None
    return out


def run(cfg: Settings, out_dir: Path) -> dict:
    con = connect(cfg)
    clean = build_clean(con, cfg, out_dir)
    outputs = [out_dir / f"{n}.parquet" for n in ("bad_monthly", "bad_asof", "members_base", "tx_base")]
    feat_summary = {}
    sets = [(month, spec, official_labels_sql(month), month, "official") for month, spec in LABEL_SETS.items()]
    sets += [(month, spec, rule_labels_sql(month, spec["known_by"]), f"{month}_rule", "rule")
             for month, spec in RULE_LABEL_SETS.items()]
    for month, spec, labels_sql, key, source in sets:
        df, diag = build_features(con, cfg, month, spec["snapshot"], labels_sql)
        for col, (_, kind, _) in FEATURES.items():
            if kind == "cat":
                df[col] = df[col].astype("string")
            elif col in df:
                df[col] = pd.to_numeric(df[col], errors="coerce").astype("float32")
        path = out_dir / f"features_{key}.parquet"
        write_parquet(df, path)
        outputs.append(path)
        feat_summary[key] = {"label_month": month, "source": source, "rows": len(df),
                             "churn_rate": float(df["y"].mean()) if len(df) else None,
                             "snapshot": spec["snapshot"], "role": spec["role"], "known_by": spec.get("known_by"),
                             "no_tx_history": float((df["has_tx_history"] == 0).mean()) if len(df) else None,
                             "cleaning": diag}
        if source == "rule":
            feat_summary[key]["vs_official"] = rule_vs_official(con, month)   # lab_all — метки этого набора
        log(f"transform: признаки {key} (срез {spec['snapshot']}, метка — {source}) — {len(df):,} пользователей, "
            f"доля оттока {feat_summary[key]['churn_rate'] if len(df) else float('nan'):.3f}; "
            f"тех. аккаунтов на срез {diag['excluded_asof']} (по всей истории было бы {diag['excluded_full']})")
    dau, monthly = build_series(con, cfg)
    write_parquet(dau, out_dir / "dau.parquet")
    write_parquet(monthly, out_dir / "monthly.parquet")
    outputs += [out_dir / "dau.parquet", out_dir / "monthly.parquet"]
    spec = {"features": [{"name": k, "group": g, "kind": kind, "description": d} for k, (g, kind, d) in FEATURES.items()]}
    write_json(out_dir / "feature_spec.json", spec)
    outputs.append(out_dir / "feature_spec.json")
    con.close()
    log(f"transform: ряды — DAU {dau['dau'].notna().sum()} дней, месяцев {len(monthly)}")
    return {"clean": clean, "features": feat_summary, "dau_days": int(dau["dau"].notna().sum()),
            "dau_missing_days": int(dau["dau"].isna().sum()), "months": len(monthly), "outputs": outputs}
