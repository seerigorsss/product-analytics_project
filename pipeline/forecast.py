"""Этап forecast: прогноз ключевых метрик Prophet и наивными baseline.

Ряды (из этапа transform, определения PA-S1; очистка на закрытие каждого месяца — ряд не знает о флагах технических
аккаунтов, поставленных позже):
  • DAU по дням — 821 день, недельная и годовая сезонность, Лунный Новый год. Основной ряд для Prophet.
  • EPS (North Star: платящие подписчики с ≥ 8 активными днями) по месяцам — 24 точки с апреля 2015 г.

Проверка: модели обучаются до FC_HOLDOUT_START и прогнозируют последний квартал данных (январь–март 2017 г.),
ошибки считаются только на нём. Для EPS дополнительно — бэктест со скользящим началом (6 точек старта,
горизонт 1–3 месяца), потому что три отложенные точки — слишком мало для вывода.
После проверки Prophet переобучается на всех данных и даёт прогноз на апрель–июнь 2017 г.
"""
from __future__ import annotations

import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .common import log, read_parquet, write_json, write_parquet
from .config import (BASE_MONTHS, END, EPS_FROM, EPS_ROLL_ORIGINS, FC_COUNTRY, FC_FUTURE_DAYS, FC_FUTURE_MONTHS,
                     FC_HOLDOUT_START, FC_INTERVAL, FC_MA_DAYS, FC_MA_MONTHS, SEED, Settings)

DAU_MODELS = {
    "prophet": "Prophet (тренд + неделя + год + праздники Тайваня)",
    "naive_week": "Наивный: последняя неделя повторяется",
    "naive_year": "Наивный: тот же день недели год назад",
    "moving_avg": f"Скользящее среднее {FC_MA_DAYS} дней",
}
EPS_MODELS = {
    "prophet": "Prophet (тренд + число дней в месяце)",
    "naive_last": "Наивный: последний месяц",
    "naive_season": "Сезонный наивный: тот же месяц год назад",
    "moving_avg": f"Скользящее среднее {FC_MA_MONTHS} месяцев",
}


def params(cfg: Settings) -> dict:
    return {"holdout_start": FC_HOLDOUT_START, "future_days": FC_FUTURE_DAYS, "future_months": FC_FUTURE_MONTHS,
            "ma_days": FC_MA_DAYS, "ma_months": FC_MA_MONTHS, "interval": FC_INTERVAL, "country": FC_COUNTRY,
            "eps_from": EPS_FROM, "roll": EPS_ROLL_ORIGINS, "seed": SEED}


def _quiet():
    logging.getLogger("cmdstanpy").disabled = True   # служебный журнал Stan: «Chain [1] start processing»
    logging.getLogger("prophet.plot").disabled = True  # «Importing plotly failed»: интерактивные графики не нужны
    logging.getLogger("prophet").setLevel(logging.ERROR)
    warnings.filterwarnings("ignore", category=FutureWarning)


def errors(y: np.ndarray, yhat: np.ndarray) -> dict:
    e = yhat - y
    ok = ~np.isnan(y) & ~np.isnan(yhat)
    e, y = e[ok], y[ok]
    return {"n": int(ok.sum()), "mae": float(np.abs(e).mean()), "rmse": float(np.sqrt((e ** 2).mean())),
            "mape": float(np.abs(e / y).mean()), "bias": float(e.mean() / y.mean()), "max_ape": float(np.abs(e / y).max())}


# ───────────────────────── DAU ─────────────────────────
def prophet_daily(train: pd.Series, horizon: pd.DatetimeIndex) -> pd.DataFrame:
    _quiet()
    from prophet import Prophet  # noqa: PLC0415 — тяжёлый импорт только на этом этапе

    _quiet()

    m = Prophet(growth="linear", yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False,
                interval_width=FC_INTERVAL, uncertainty_samples=1000)
    m.add_country_holidays(country_name=FC_COUNTRY)
    m.fit(pd.DataFrame({"ds": train.index, "y": train.values}).dropna())
    np.random.seed(SEED)   # интервалы Prophet считаются сэмплированием — фиксируем для воспроизводимости
    fc = m.predict(pd.DataFrame({"ds": horizon}))
    hol_cols = [c for c in ("holidays",) if c in fc]
    out = fc[["ds", "yhat", "yhat_lower", "yhat_upper", "trend", "weekly", "yearly", *hol_cols]].set_index("ds")
    out["holiday_names"] = ""
    if m.train_holiday_names is not None and len(m.train_holiday_names):
        names = [n for n in m.train_holiday_names if n in fc]
        active = fc[names].abs() > 1e-9
        out["holiday_names"] = active.apply(lambda r: ", ".join(r.index[r.to_numpy()]), axis=1).to_numpy()
    return out


def naive_daily(series: pd.Series, horizon: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    filled = series.interpolate(limit_direction="both")   # для baseline пропуски дней интерполируются
    last_week = filled.iloc[-7:]
    by_dow = {d.dayofweek: v for d, v in last_week.items()}
    year = filled.reindex(horizon - pd.Timedelta(days=364)).to_numpy()
    return {"naive_week": np.array([by_dow[d.dayofweek] for d in horizon], dtype=float),
            "naive_year": year.astype(float),
            "moving_avg": np.full(len(horizon), float(filled.iloc[-FC_MA_DAYS:].mean()))}


def forecast_dau(dau: pd.DataFrame) -> dict:
    s = dau.set_index("log_date")["dau"].astype(float).asfreq("D")
    h_start = pd.Timestamp(FC_HOLDOUT_START)
    train, test = s[s.index < h_start], s[s.index >= h_start]
    pf = prophet_daily(train, test.index)
    preds = {"prophet": pf["yhat"].to_numpy(), **naive_daily(train, test.index)}
    y = test.to_numpy()
    metrics = {k: errors(y, v) for k, v in preds.items()}
    inside = (y >= pf["yhat_lower"].to_numpy()) & (y <= pf["yhat_upper"].to_numpy())
    metrics["prophet"]["interval_coverage"] = float(np.nanmean(np.where(np.isnan(y), np.nan, inside)))

    hold = pd.DataFrame({"ds": test.index, "y": y, **{f"yhat_{k}": v for k, v in preds.items()},
                         "lower": pf["yhat_lower"].to_numpy(), "upper": pf["yhat_upper"].to_numpy(),
                         "holiday_names": pf["holiday_names"].to_numpy()})
    hold["week"] = ((hold["ds"] - h_start).dt.days // 7) + 1
    by_week = []
    for w, g in hold.groupby("week"):
        row = {"week": int(w), "from": g["ds"].min(), "to": g["ds"].max()}
        for k in preds:
            row[k] = errors(g["y"].to_numpy(), g[f"yhat_{k}"].to_numpy())["mape"]
        by_week.append(row)
    by_month = []
    for mth, g in hold.groupby(hold["ds"].dt.strftime("%Y-%m")):
        row = {"month": mth}
        for k in preds:
            e = errors(g["y"].to_numpy(), g[f"yhat_{k}"].to_numpy())
            row[f"{k}_mape"], row[f"{k}_bias"] = e["mape"], e["bias"]
        by_month.append(row)
    hold["ape_prophet"] = (hold["yhat_prophet"] - hold["y"]).abs() / hold["y"]
    worst = hold.nlargest(10, "ape_prophet")[["ds", "y", "yhat_prophet", "ape_prophet", "holiday_names"]]

    # прогноз вперёд: Prophet на всех данных
    future_idx = pd.date_range(s.index.max() + pd.Timedelta(days=1), periods=FC_FUTURE_DAYS, freq="D")
    pf_all = prophet_daily(s, future_idx)
    future = pd.DataFrame({"ds": future_idx, "yhat_prophet": pf_all["yhat"].to_numpy(),
                           "lower": pf_all["yhat_lower"].to_numpy(), "upper": pf_all["yhat_upper"].to_numpy(),
                           **{f"yhat_{k}": v for k, v in naive_daily(s, future_idx).items()}})
    def base_of(series: pd.Series) -> float:   # как в PA-S1: среднее месячных средних базовых месяцев
        in_base = series[series.index.strftime("%Y-%m").isin(BASE_MONTHS)]
        return float(in_base.groupby(in_base.index.strftime("%Y-%m")).mean().mean())

    base = base_of(s)
    base_s1 = base_of(dau.set_index("log_date")["dau_s1def"].astype(float)) if "dau_s1def" in dau else base
    return {"metrics": metrics, "by_week": by_week, "by_month": by_month, "worst_days": worst.to_dict("records"),
            "holdout": hold, "future": future, "train_days": int(train.notna().sum()), "test_days": int(test.notna().sum()),
            "base": base, "base_s1def": base_s1, "future_mean": float(future["yhat_prophet"].mean()),
            "future_by_month": future.groupby(future["ds"].dt.strftime("%Y-%m"))["yhat_prophet"].mean().to_dict()}


# ───────────────────────── EPS ─────────────────────────
def prophet_monthly(train: pd.Series, horizon: pd.DatetimeIndex) -> pd.DataFrame:
    from prophet import Prophet  # noqa: PLC0415

    _quiet()
    df = pd.DataFrame({"ds": train.index, "y": train.values})
    df["days_in_month"] = df["ds"].dt.days_in_month
    m = Prophet(growth="linear", yearly_seasonality=False, weekly_seasonality=False, daily_seasonality=False,
                n_changepoints=min(10, max(1, len(df) // 3)), interval_width=FC_INTERVAL, uncertainty_samples=1000)
    m.add_regressor("days_in_month")
    m.fit(df)
    fut = pd.DataFrame({"ds": horizon})
    fut["days_in_month"] = fut["ds"].dt.days_in_month
    np.random.seed(SEED)
    return m.predict(fut).set_index("ds")[["yhat", "yhat_lower", "yhat_upper"]]


def naive_monthly(series: pd.Series, horizon: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    season = series.reindex(horizon - pd.DateOffset(months=12)).to_numpy(float)
    return {"naive_last": np.full(len(horizon), float(series.iloc[-1])),
            "naive_season": season,
            "moving_avg": np.full(len(horizon), float(series.iloc[-FC_MA_MONTHS:].mean()))}


def forecast_eps(monthly: pd.DataFrame) -> dict:
    s = monthly.set_index("month_start")["eps"].astype(float)
    s.index = pd.DatetimeIndex(s.index).to_period("M").to_timestamp()
    s = s[s.index >= pd.Timestamp(f"{EPS_FROM}-01")].asfreq("MS")
    h_start = pd.Timestamp(FC_HOLDOUT_START)
    train, test = s[s.index < h_start], s[s.index >= h_start]
    pf = prophet_monthly(train, test.index)
    preds = {"prophet": pf["yhat"].to_numpy(), **naive_monthly(train, test.index)}
    y = test.to_numpy()
    metrics = {k: errors(y, v) for k, v in preds.items()}
    inside = (y >= pf["yhat_lower"].to_numpy()) & (y <= pf["yhat_upper"].to_numpy())
    metrics["prophet"]["interval_coverage"] = float(inside.mean())
    hold = pd.DataFrame({"ds": test.index, "y": y, **{f"yhat_{k}": v for k, v in preds.items()},
                         "lower": pf["yhat_lower"].to_numpy(), "upper": pf["yhat_upper"].to_numpy()})

    # бэктест со скользящим началом: старт = последний месяц обучения, прогноз на 1–3 месяца вперёд
    rows = []
    last_origin = h_start - pd.DateOffset(months=1)
    origins = [last_origin - pd.DateOffset(months=i) for i in range(EPS_ROLL_ORIGINS - 1, -1, -1)]
    for origin in origins:
        tr = s[s.index <= origin]
        hz = pd.date_range(origin + pd.DateOffset(months=1), periods=3, freq="MS")
        hz = hz[hz <= s.index.max()]
        p_roll = {"prophet": prophet_monthly(tr, hz)["yhat"].to_numpy(), **naive_monthly(tr, hz)}
        for i, ds in enumerate(hz):
            for k, v in p_roll.items():
                rows.append({"origin": origin, "ds": ds, "h": i + 1, "model": k, "y": float(s[ds]), "yhat": float(v[i]),
                             "ape": abs(float(v[i]) - float(s[ds])) / float(s[ds])})
    roll = pd.DataFrame(rows)
    roll_mape = roll.groupby(["model", "h"])["ape"].mean().unstack("h")
    roll_all = roll.groupby("model")["ape"].mean()

    future_idx = pd.date_range(s.index.max() + pd.DateOffset(months=1), periods=FC_FUTURE_MONTHS, freq="MS")
    pf_all = prophet_monthly(s, future_idx)
    future = pd.DataFrame({"ds": future_idx, "yhat_prophet": pf_all["yhat"].to_numpy(),
                           "lower": pf_all["yhat_lower"].to_numpy(), "upper": pf_all["yhat_upper"].to_numpy(),
                           **{f"yhat_{k}": v for k, v in naive_monthly(s, future_idx).items()}})
    base = float(s[s.index.strftime("%Y-%m").isin(BASE_MONTHS)].mean())
    base_s1 = base
    if "eps_s1def" in monthly:   # база в определении PA-S1 (флаги по всей истории): от неё зафиксирована цель +5 %
        m_s1 = monthly.assign(m=pd.to_datetime(monthly["month_start"]).dt.strftime("%Y-%m"))
        base_s1 = float(m_s1.loc[m_s1["m"].isin(BASE_MONTHS), "eps_s1def"].astype(float).mean())
    return {"metrics": metrics, "holdout": hold, "future": future, "series": s.rename("eps").reset_index(),
            "rolling": roll, "rolling_mape": {m: {int(h): float(v) for h, v in r.items()} for m, r in roll_mape.iterrows()},
            "rolling_mape_all": roll_all.to_dict(), "train_months": int(len(train)), "test_months": int(len(test)),
            "base": base, "base_s1def": base_s1, "target": 1.05 * base_s1}


def run(cfg: Settings, out_dir: Path) -> dict:
    _quiet()
    tdir = cfg.s3 / "transform"
    dau = read_parquet(tdir / "dau.parquet")
    monthly = read_parquet(tdir / "monthly.parquet")
    log("forecast: DAU — Prophet и baseline на отложенном квартале")
    d = forecast_dau(dau)
    log("forecast: DAU MAPE — " + ", ".join(f"{k} {v['mape']:.2%}" for k, v in d["metrics"].items()))
    log("forecast: EPS — Prophet и baseline, бэктест со скользящим началом")
    e = forecast_eps(monthly)
    log("forecast: EPS MAPE (отложенный квартал) — " + ", ".join(f"{k} {v['mape']:.2%}" for k, v in e["metrics"].items()))

    write_parquet(d["holdout"], out_dir / "dau_holdout.parquet")
    write_parquet(d["future"], out_dir / "dau_future.parquet")
    write_parquet(e["holdout"], out_dir / "eps_holdout.parquet")
    write_parquet(e["future"], out_dir / "eps_future.parquet")
    write_parquet(e["rolling"], out_dir / "eps_rolling.parquet")
    result = {
        "holdout_start": FC_HOLDOUT_START, "end": END,
        "dau": {"models": DAU_MODELS, "metrics": d["metrics"], "by_week": d["by_week"], "by_month": d["by_month"],
                "worst_days": d["worst_days"], "train_days": d["train_days"], "test_days": d["test_days"],
                "base": d["base"], "base_s1def": d["base_s1def"], "future_mean": d["future_mean"],
                "future_by_month": d["future_by_month"]},
        "eps": {"models": EPS_MODELS, "metrics": e["metrics"], "rolling_mape": e["rolling_mape"],
                "rolling_mape_all": e["rolling_mape_all"], "train_months": e["train_months"],
                "test_months": e["test_months"], "base": e["base"], "base_s1def": e["base_s1def"], "target": e["target"],
                "future": e["future"].to_dict("records"), "holdout": e["holdout"].to_dict("records")},
    }
    write_json(out_dir / "forecast.json", result)
    best_dau = min(d["metrics"], key=lambda k: d["metrics"][k]["mape"])
    best_eps = min(e["rolling_mape_all"], key=e["rolling_mape_all"].get)
    outputs = [out_dir / f for f in ("forecast.json", "dau_holdout.parquet", "dau_future.parquet", "eps_holdout.parquet",
                                     "eps_future.parquet", "eps_rolling.parquet")]
    return {"dau_best": best_dau, "dau_prophet_mape": d["metrics"]["prophet"]["mape"], "eps_best_rolling": best_eps,
            "outputs": outputs}
