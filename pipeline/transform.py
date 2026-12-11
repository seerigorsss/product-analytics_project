"""Этап transform: очистка по правилам PA-S1, признаки для модели оттока и ряды метрик для прогноза.

Выходы (data/processed/<режим>/s3/transform/):
  bad_users.parquet       технические аккаунты T1/T2 (PA-S1 §2.2.4)
  tx_clean.parquet        транзакции после очистки (PA-S1 §2.2.6): без дублей, в окне, с флагами valid_period / amount_outlier
  members_clean.parquet   профили после очистки (PA-S1 §2.2.6)
  features_<месяц>.parquet  признаки на дату среза + метка оттока для каждого набора меток
  dau.parquet             DAU по дням окна
  monthly.parquet         по месяцам: платящие, EPS (North Star), MAU
  feature_spec.json       список признаков, их тип и описание

Защита от утечки: для набора меток месяца M дата среза T — первое число M. Все признаки считаются только по
транзакциям с transaction_date < T и логам с log_date < T. Метка (нет новой подписки 30 дней после окончания
в месяце M) становится известна не раньше T + 30 дней.
"""
from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from .common import connect, log, write_json, write_parquet
from .config import (ACTIVITY_LOOKBACK, CHURN_WINDOW, EARLY_RENEWAL, END, ENGAGED_DAYS, LABEL_SETS, MONTHS,
                     SECS_PER_DAY, START, Settings)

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
    return {"label_sets": LABEL_SETS, "lookback": ACTIVITY_LOOKBACK, "features": list(FEATURES),
            "churn_window": CHURN_WINDOW, "early_renewal": EARLY_RENEWAL, "engaged_days": ENGAGED_DAYS}


def daily_parts(cfg: Settings, months: list[str]) -> str:
    paths = [(cfg.proc / "user_daily" / f"ym={m}").as_posix() for m in months
             if (cfg.proc / "user_daily" / f"ym={m}").is_dir()]
    if not paths:
        return "(SELECT * FROM user_daily_raw WHERE false)"
    return "read_parquet([" + ", ".join(f"'{p}/*.parquet'" for p in paths) + "], hive_partitioning = false)"


def daily_sql(source: str) -> str:
    """Чистые активные дни (PA-S1 §2.2.6): в окне, хотя бы 1 трек, без технических аккаунтов."""
    return f"""
        SELECT d.uid, d.log_date, d.num_25, d.num_50, d.num_75, d.num_985, d.num_100, d.num_unq, d.total_secs,
               d.num_25 + d.num_50 + d.num_75 + d.num_985 + d.num_100 AS plays
        FROM {source} d
        WHERE d.log_date BETWEEN DATE '{START}' AND DATE '{END}'
          AND d.num_25 + d.num_50 + d.num_75 + d.num_985 + d.num_100 >= 1
          AND NOT EXISTS (SELECT 1 FROM bad_users b WHERE b.uid = d.uid)"""


def build_clean(con: duckdb.DuckDBPyConnection, cfg: Settings, out_dir: Path) -> dict:
    P = cfg.proc.as_posix()
    con.execute(f"CREATE OR REPLACE VIEW members_raw AS SELECT * FROM read_parquet('{P}/members.parquet')")
    con.execute(f"CREATE OR REPLACE VIEW transactions_raw AS SELECT * FROM read_parquet('{P}/transactions.parquet')")
    con.execute(f"CREATE OR REPLACE VIEW labels AS SELECT * FROM read_parquet('{P}/labels.parquet')")
    con.execute(f"CREATE OR REPLACE VIEW user_daily_raw AS SELECT * FROM read_parquet('{P}/user_daily/*/*.parquet', hive_partitioning = false)")

    # технические аккаунты — правила T1/T2 PA-S1 §2.2.4. Результат тот же, что у PA-S1, но памяти нужно на порядки
    # меньше: группировка всех 410 млн строк по 5 млн пользователей заменена двумя лёгкими проходами.
    # 1) считаем только «подозрительные» дни (некорректные секунды или ≥ 23 ч) — это доли процента строк;
    # 2) число всех дней (для правила T1) — только для кандидатов, их тысячи.
    con.execute(f"""
    CREATE OR REPLACE TEMP TABLE bad_candidates AS
    SELECT uid,
           COUNT(*) FILTER (WHERE n_bad_secs > 0 OR total_secs > {SECS_PER_DAY}) AS impossible_days,
           COUNT(*) FILTER (WHERE total_secs >= {SECS_PER_DAY - 3600})           AS nonstop_days
    FROM user_daily_raw
    WHERE n_bad_secs > 0 OR total_secs >= {SECS_PER_DAY - 3600}
    GROUP BY uid
    HAVING impossible_days >= 5 OR nonstop_days >= 7""")
    con.execute("""
    CREATE OR REPLACE TABLE bad_users AS
    WITH n AS (
        SELECT uid, COUNT(*) AS n_days FROM user_daily_raw
        WHERE uid IN (SELECT uid FROM bad_candidates) GROUP BY uid)
    SELECT c.uid, n.n_days, c.impossible_days, c.nonstop_days,
           CASE WHEN c.impossible_days >= 5 AND c.impossible_days >= 0.5 * n.n_days
                THEN 'T1' ELSE 'T2' END AS reason
    FROM bad_candidates c JOIN n USING (uid)
    WHERE (c.impossible_days >= 5 AND c.impossible_days >= 0.5 * n.n_days) OR c.nonstop_days >= 7""")

    # профили и транзакции — правила очистки PA-S1 §2.2.6
    con.execute(f"""
    CREATE OR REPLACE TABLE members_clean AS
    SELECT m.uid, m.city,
           CASE WHEN m.bd BETWEEN 10 AND 80 THEN m.bd END AS age,
           COALESCE(m.gender, 'unknown') AS gender,
           m.registered_via,
           CASE WHEN m.registration_date BETWEEN DATE '2004-01-01' AND DATE '{END}' THEN m.registration_date END AS registration_date
    FROM members_raw m
    WHERE NOT EXISTS (SELECT 1 FROM bad_users b WHERE b.uid = m.uid)
    QUALIFY row_number() OVER (PARTITION BY m.uid ORDER BY m.registration_date) = 1""")
    con.execute(f"""
    CREATE OR REPLACE TABLE tx_clean AS
    WITH t AS (SELECT DISTINCT * EXCLUDE (src) FROM transactions_raw),
    med AS (SELECT median(actual_amount_paid * 30.0 / payment_plan_days) AS m FROM t
            WHERE is_cancel = 0 AND actual_amount_paid > 0 AND payment_plan_days > 0)
    SELECT t.*,
           COALESCE(t.is_cancel = 0 AND t.payment_plan_days > 0 AND t.expire_date >= t.transaction_date
                    AND t.expire_date <= t.transaction_date + 800, false)                           AS valid_period,
           COALESCE(t.payment_plan_days > 0
                    AND t.actual_amount_paid * 30.0 / t.payment_plan_days > 5 * med.m, false)        AS amount_outlier
    FROM t CROSS JOIN med
    WHERE t.transaction_date BETWEEN DATE '{START}' AND DATE '{END}'
      AND NOT EXISTS (SELECT 1 FROM bad_users b WHERE b.uid = t.uid)""")
    sizes = {}
    for name in ("bad_users", "members_clean", "tx_clean"):
        path = (out_dir / f"{name}.parquet").as_posix()
        con.execute(f"COPY {name} TO '{path}' (FORMAT parquet, COMPRESSION zstd)")
        sizes[name] = con.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0]
        # дальше читаем из Parquet: в памяти не держим ~23 млн транзакций
        con.execute(f"DROP TABLE {name}")
        con.execute(f"CREATE VIEW {name} AS SELECT * FROM read_parquet('{path}')")
    log(f"transform: очистка — технических аккаунтов {sizes['bad_users']}, транзакций {sizes['tx_clean']:,}")
    return sizes


def build_features(con: duckdb.DuckDBPyConnection, cfg: Settings, month: str, snapshot: str) -> pd.DataFrame:
    T = f"DATE '{snapshot}'"
    snap = pd.Timestamp(snapshot)
    log_months = [str(p) for p in pd.period_range(snap - pd.Timedelta(days=ACTIVITY_LOOKBACK), snap - pd.Timedelta(days=1), freq="M")]
    con.execute(f"""
    CREATE OR REPLACE TEMP TABLE lab AS
    SELECT l.uid, l.is_churn
    FROM labels l
    WHERE l.label_month = '{month}' AND NOT EXISTS (SELECT 1 FROM bad_users b WHERE b.uid = l.uid)""")
    con.execute(f"""
    CREATE OR REPLACE TEMP TABLE t AS
    SELECT x.* FROM tx_clean x WHERE x.transaction_date < {T} AND x.uid IN (SELECT uid FROM lab)""")
    return con.execute(f"""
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
        FROM ({daily_sql(daily_parts(cfg, log_months))})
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
    LEFT JOIN members_clean m USING (uid)
    ORDER BY lab.uid
    """).df()


def build_series(con: duckdb.DuckDBPyConnection, cfg: Settings) -> tuple[pd.DataFrame, pd.DataFrame]:
    """DAU по дням и по месяцам: платящие подписчики, EPS (≥ 8 активных дней), MAU — определения PA-S1 §3."""
    con.execute("CREATE OR REPLACE TEMP VIEW paid_tx AS SELECT * FROM tx_clean WHERE valid_period AND actual_amount_paid > 0")
    dau_parts, monthly = [], []
    for m in MONTHS:
        src = daily_sql(daily_parts(cfg, [m]))
        dau_parts.append(con.execute(f"SELECT log_date, COUNT(*) AS dau FROM ({src}) GROUP BY 1").df())
        row = con.execute(f"""
        WITH cov AS (
            SELECT DISTINCT uid FROM paid_tx
            WHERE DATE '{m}-01' BETWEEN CAST(date_trunc('month', transaction_date) AS DATE)
                                    AND CAST(date_trunc('month', LEAST(expire_date, DATE '{END}')) AS DATE)
        ), act AS (SELECT uid, COUNT(*) AS active_days FROM ({src}) GROUP BY uid)
        SELECT (SELECT COUNT(*) FROM cov)                                                         AS paying,
               (SELECT COUNT(*) FROM cov LEFT JOIN act USING (uid) WHERE COALESCE(act.active_days, 0) >= {ENGAGED_DAYS}) AS eps,
               (SELECT AVG(COALESCE(act.active_days, 0)) FROM cov LEFT JOIN act USING (uid))      AS active_days_per_payer,
               (SELECT COUNT(*) FROM act)                                                         AS mau
        """).fetchone()
        monthly.append((pd.Timestamp(f"{m}-01"), *row))
    dau = pd.concat(dau_parts, ignore_index=True).sort_values("log_date").reset_index(drop=True)
    dau["log_date"] = pd.to_datetime(dau["log_date"])
    full = pd.DataFrame({"log_date": pd.date_range(START, END, freq="D")})
    dau = full.merge(dau, on="log_date", how="left")    # дни без записей остаются пустыми — видно в validate/отчёте
    monthly = pd.DataFrame(monthly, columns=["month_start", "paying", "eps", "active_days_per_payer", "mau"])
    return dau, monthly


def run(cfg: Settings, out_dir: Path) -> dict:
    con = connect(cfg)
    sizes = build_clean(con, cfg, out_dir)
    outputs = [out_dir / f"{n}.parquet" for n in ("bad_users", "members_clean", "tx_clean")]
    feat_summary = {}
    for month, spec in LABEL_SETS.items():
        df = build_features(con, cfg, month, spec["snapshot"])
        for col, (_, kind, _) in FEATURES.items():
            if kind == "cat":
                df[col] = df[col].astype("string")
            elif col in df:
                df[col] = pd.to_numeric(df[col], errors="coerce").astype("float32")
        path = out_dir / f"features_{month}.parquet"
        write_parquet(df, path)
        outputs.append(path)
        feat_summary[month] = {"rows": len(df), "churn_rate": float(df["y"].mean()) if len(df) else None,
                               "snapshot": spec["snapshot"], "role": spec["role"],
                               "no_tx_history": float((df["has_tx_history"] == 0).mean()) if len(df) else None}
        log(f"transform: признаки {month} (срез {spec['snapshot']}) — {len(df):,} пользователей, "
            f"доля оттока {feat_summary[month]['churn_rate']:.3f}")
    dau, monthly = build_series(con, cfg)
    write_parquet(dau, out_dir / "dau.parquet")
    write_parquet(monthly, out_dir / "monthly.parquet")
    outputs += [out_dir / "dau.parquet", out_dir / "monthly.parquet"]
    spec = {"features": [{"name": k, "group": g, "kind": kind, "description": d} for k, (g, kind, d) in FEATURES.items()]}
    write_json(out_dir / "feature_spec.json", spec)
    outputs.append(out_dir / "feature_spec.json")
    con.close()
    log(f"transform: ряды — DAU {dau['dau'].notna().sum()} дней, месяцев {len(monthly)}")
    return {"clean": sizes, "features": feat_summary, "dau_days": int(dau["dau"].notna().sum()),
            "dau_missing_days": int(dau["dau"].isna().sum()), "months": len(monthly), "outputs": outputs}
