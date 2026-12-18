"""Этап report: графики, сводка ключевых чисел и краткий отчёт в reports/.

  reports/summary_s3_<режим>_p<доля>.json   ключевые числа прогона (только агрегаты)
  reports/pa_s3_report_<режим>_p<доля>.md   краткий отчёт: модели, порог, прогноз, решение
  reports/s3_<режим>_p<доля>/*.png          графики (те же функции рисуют их в ноутбуке)

Здесь же — сверка с PA-S1: база EPS и DAU, посчитанная пайплайном, должна совпасть с summary PA-S1.
"""
from __future__ import annotations

import platform
import sys
import time
from pathlib import Path

import matplotlib
import pandas as pd

from .common import dec, log, money, num, pct, read_json, read_parquet, write_json
from .config import BUDGET_SHARE, LABEL_SETS, ROOT, SAVE_RATE, Settings

NOTEBOOK = ROOT / "pa_s3_churn_forecast.ipynb"


def params(cfg: Settings) -> dict:
    s1 = cfg.reports / f"summary_{cfg.tag}.json"     # сводка PA-S1 для сверки: изменилась — отчёт пересобирается
    return {"tag": cfg.tag, "s1_summary": [s1.stat().st_size, int(s1.stat().st_mtime)] if s1.is_file() else None}


def load_artifacts(cfg: Settings) -> dict:
    """Всё, что нужно отчёту и ноутбуку, одним словарём."""
    s3 = cfg.s3
    return {
        "validation": read_json(s3 / "validate" / "validation.json"),
        "transform": read_json(s3 / "transform" / "_stage.json")["summary"],
        "spec": read_json(s3 / "transform" / "feature_spec.json")["features"],
        "metrics": read_json(s3 / "model" / "metrics.json"),
        "pred_holdout": read_parquet(s3 / "model" / "predictions_holdout.parquet"),
        "curves": read_parquet(s3 / "model" / "profit_curves_holdout.parquet"),
        "forecast": read_json(s3 / "forecast" / "forecast.json"),
        "dau": read_parquet(s3 / "transform" / "dau.parquet"),
        "monthly": read_parquet(s3 / "transform" / "monthly.parquet"),
        "dau_holdout": read_parquet(s3 / "forecast" / "dau_holdout.parquet"),
        "dau_future": read_parquet(s3 / "forecast" / "dau_future.parquet"),
        "eps_holdout": read_parquet(s3 / "forecast" / "eps_holdout.parquet"),
        "eps_future": read_parquet(s3 / "forecast" / "eps_future.parquet"),
        "eps_rolling": read_parquet(s3 / "forecast" / "eps_rolling.parquet"),
    }


def s1_consistency(cfg: Settings, fc: dict, transform: dict | None = None) -> dict:
    """Сверка с PA-S1. В определении PA-S1 (технические аккаунты по всей истории) база EPS и DAU должна совпасть
    до единицы. Ряды для прогноза очищены на дату (закрытие месяца) — их отличие от PA-S1 показывается отдельно."""
    path = cfg.reports / f"summary_{cfg.tag}.json"
    if not path.is_file():
        return {"available": False}
    s1 = read_json(path)
    out = {"available": True, "source": path.relative_to(cfg.root).as_posix()}
    pairs = {"eps_base": (fc["eps"].get("base_s1def", fc["eps"]["base"]), fc["eps"]["base"], s1.get("baseline", {}).get("nsm")),
             "dau_base": (fc["dau"].get("base_s1def", fc["dau"]["base"]), fc["dau"]["base"], s1.get("dau_base"))}
    for key, (s1def, asof, theirs) in pairs.items():
        s1def, asof = s1def * cfg.scale, asof * cfg.scale
        out[key] = {"s3": s1def, "s1": theirs, "rel_diff": (s1def - theirs) / theirs if theirs else None,
                    "ok": bool(theirs) and abs(s1def - theirs) / theirs < 1e-6,
                    "asof": asof, "asof_rel_diff": (asof - theirs) / theirs if theirs else None}
    if transform and s1.get("bad_users") is not None:
        full = transform["clean"]["asof"][transform["clean"]["full_cutoff"]]["bad_users"] * cfg.scale
        out["bad_users"] = {"s3": full, "s1": s1["bad_users"] * cfg.scale, "ok": full == s1["bad_users"] * cfg.scale}
    return out


def campaign(metrics: dict, cfg: Settings) -> dict:
    """Решение по лучшей модели: порог с валидации, результат на отложенном месяце и в масштабе всей базы."""
    best = metrics["best"]
    h = metrics["thresholds"][best]["profit_opt"]["holdout"]
    cost = metrics["cost"]
    return {"model": best, "threshold": h["threshold"], "flagged": h["flagged"] * cfg.scale,
            "flagged_share": h["flagged_share"], "precision": h["precision"], "recall": h["recall"],
            "tp": h["tp"] * cfg.scale, "fp": h["fp"] * cfg.scale, "fn": h["fn"] * cfg.scale,
            "expected_saved": h["tp"] * cfg.scale * cost["save_rate"],
            "profit_month": h["profit"] * cfg.scale, "profit_per_1000": h["profit_per_1000"],
            "fp_spend": h["fp_spend"] * cfg.scale, "fn_lost": h["fn_lost"] * cfg.scale,
            "oracle_threshold": metrics["thresholds"][best]["oracle_holdout"]["threshold"],
            "oracle_profit_per_1000": metrics["thresholds"][best]["oracle_holdout"]["profit_per_1000"],
            "rule_profit_per_1000": metrics["thresholds"]["rule"]["profit_opt"]["holdout"]["profit_per_1000"],
            "everyone_profit_per_1000": metrics["contact_everyone"]["profit_per_1000"],
            "budget": {**metrics["thresholds"][best]["budget"]["holdout"],
                       "flagged": metrics["thresholds"][best]["budget"]["holdout"]["flagged"] * cfg.scale}}


def ab_design(c: dict, churn_rate_flagged: float, alpha: float = 0.05, power: float = 0.8) -> dict:
    """Размер A/B-теста кампании в целевом сегменте: обнаружить ожидаемый прирост доли продлений."""
    from statistics import NormalDist  # noqa: PLC0415

    p0 = 1 - churn_rate_flagged                  # продлевают без кампании
    delta = SAVE_RATE * churn_rate_flagged       # ожидаемый прирост: «спасаем» долю r от уходящих
    z = NormalDist().inv_cdf(1 - alpha / 2) + NormalDist().inv_cdf(power)
    n_group = z ** 2 * 2 * p0 * (1 - p0) / delta ** 2 if delta > 0 else float("inf")
    monthly = c["flagged"] if c["flagged"] else c["budget"]["flagged"]   # без прибыльного сегмента — верхние 10 % риска
    months = 2 * n_group / monthly if monthly else float("inf")
    return {"p0": p0, "delta": delta, "n_per_group": n_group, "months_50_50": months,
            "segment": "порог по прибыли" if c["flagged"] else f"верхние {BUDGET_SHARE:.0%} риска"}


def write_markdown(cfg: Settings, art: dict, summary: dict) -> Path:
    m, fc = art["metrics"], art["forecast"]
    names = m["model_names"]
    best = m["best"]
    rows = []
    for k in names:
        h, v, t = m["metrics"]["holdout"][k], m["metrics"]["valid"][k], m["metrics"]["train"][k]
        ece = m["calibration"].get(k, {}).get("ece")
        rows.append(f"| {names[k]} | {dec(t['roc_auc'])} | {dec(v['roc_auc'])} | **{dec(h['roc_auc'])}** "
                    f"[{dec(h.get('auc_low'))}; {dec(h.get('auc_high'))}] | {dec(h['pr_auc'])} | {dec(h['brier'], 4)} | "
                    f"{dec(ece) if ece is not None else '—'} |")
    c = summary["campaign"]
    dau_rows = [f"| {fc['dau']['models'][k]} | {pct(v['mape'], 2)} | {num(v['mae'] * cfg.scale)} | {pct(v['bias'], 2)} |"
                for k, v in fc["dau"]["metrics"].items()]
    eps_rows = [f"| {fc['eps']['models'][k]} | {pct(fc['eps']['metrics'][k]['mape'], 2)} | "
                f"{pct(fc['eps']['rolling_mape_all'].get(k), 2)} |" for k in fc["eps"]["metrics"]]
    perm = ", ".join(f"`{r['feature']}`" for r in m["permutation"][:6])
    lag_rows = []
    for r in m["label_lag"]["scenarios"]:
        if "holdout" not in r:
            lag_rows.append(f"| {r['label']} | {r['known_by']} | — | — | пропущен: {r.get('skipped', '')} | — | — | — | — |")
            continue
        h, d = r["holdout"], r.get("diff_vs_official")
        lag_rows.append(f"| {r['label']} | {r['known_by']} | {num(r['n_train'] * cfg.scale)} | {pct(r['train_churn'])} | "
                        f"{dec(h['roc_auc'])} [{dec(h.get('auc_low'))}; {dec(h.get('auc_high'))}] | "
                        f"{dec(d['diff'], 4) + ' [' + dec(d['low'], 4) + '; ' + dec(d['high'], 4) + ']' if d else '—'} | "
                        f"{dec(h['pr_auc'])} | {pct(h['mean_pred'], 2)} / {pct(h['churn_rate'], 2)} | "
                        f"{money(r['threshold']['holdout']['profit_per_1000'])} |")
    chk = summary["s1_check"]
    if chk.get("available"):
        e, d = chk["eps_base"], chk["dau_base"]
        s1_text = (("В определении PA-S1 (технические аккаунты по всей истории) совпадает"
                    if e["ok"] and d["ok"] else "Расходится — сводка PA-S1 от другого прогона данных?")
                   + f". EPS база: {num(e['s3'])} (PA-S1: {num(e['s1'])}); DAU база: {num(d['s3'])} (PA-S1: {num(d['s1'])}). "
                   + f"Ряды для прогноза очищены на закрытие каждого месяца: база EPS {num(e['asof'])} "
                   + f"({pct(e['asof_rel_diff'], 3)} к PA-S1), DAU {num(d['asof'])} ({pct(d['asof_rel_diff'], 3)}).")
    else:
        s1_text = "Сводки PA-S1 для этого режима нет — сверка пропущена."
    text = f"""# PA-S3 · Модели оттока и прогноз — отчёт прогона `{cfg.tag}`

Сформирован этапом `report` пайплайна ({time.strftime('%Y-%m-%d %H:%M')}). Подробный разбор с интерпретацией —
в ноутбуке `pa_s3_churn_forecast.ipynb`.{' **Демо-данные: числа не относятся к KKBox.**' if cfg.data_mode == 'fake' else ''}

## Отток

Задача: на 1-е число месяца для пользователей, у которых подписка заканчивается в этом месяце, предсказать отток —
нет новой действующей подписки в течение 30 дней после окончания (официальная метка KKBox). Признаки и правила
очистки (технические аккаунты, выбросы цены) — только по данным до даты среза. Обучение — метки {m['train_month']}
(срез {LABEL_SETS[m['train_month']]['snapshot']}), отложенная выборка — метки {m['holdout_month']}
(срез {LABEL_SETS[m['holdout_month']]['snapshot']}). Это ретроспективная проверка вне времени: исходы февраля
известны только к концу марта, поэтому на 1 марта такой модели ещё нет (см. «Лаг меток»).

| Модель | ROC-AUC обучение | ROC-AUC валидация | ROC-AUC отложенная [95 % ДИ] | PR-AUC | Brier | ECE |
|---|---|---|---|---|---|---|
{chr(10).join(rows)}

Лучшая модель по валидации — **{names[best]}**. Самые важные признаки (permutation importance): {perm}.

**Порог и цена ошибки.** Ложное срабатывание стоит {money(m['cost']['fp_cost'])}, пропуск — {money(m['cost']['fn_cost'])}
упущенной ожидаемой прибыли. Порог {dec(c['threshold'], 2)} выбран на валидации по максимуму прибыли. На отложенном месяце:
в кампанию попадает {pct(c['flagged_share'])} пользователей ({num(c['flagged'])}), precision {pct(c['precision'])},
recall {pct(c['recall'])}, ожидаемая прибыль {money(c['profit_month'])} за месяц ({money(c['profit_per_1000'])} на 1000
пользователей; правило — {money(c['rule_profit_per_1000'])}, «всем» — {money(c['everyone_profit_per_1000'])}).

## Лаг меток: что можно было знать на 1 марта

Та же модель ({names[best]}) и те же параметры, обучение на разных метках, проверка — официальные метки марта:

| Обучающие метки | Известны к | Обучение | Отток в обучении | ROC-AUC [95 % ДИ] | Δ к официальным | PR-AUC | Средний прогноз / факт | Прибыль на 1000 при пороге с валидации |
|---|---|---|---|---|---|---|---|---|
{chr(10).join(lag_rows)}

## Прогноз

DAU, отложенный квартал с {fc['holdout_start']}:

| Модель | MAPE | MAE | Смещение |
|---|---|---|---|
{chr(10).join(dau_rows)}

EPS (North Star) по месяцам:

| Модель | MAPE, отложенный квартал | MAPE, бэктест 6 стартов × 1–3 мес. |
|---|---|---|
{chr(10).join(eps_rows)}

## Сверка с PA-S1

{s1_text}
"""
    path = cfg.reports / f"pa_s3_report_{cfg.tag}.md"
    path.write_text(text, encoding="utf-8")
    return path


def run(cfg: Settings, out_dir: Path) -> dict:
    if "ipykernel" not in sys.modules:   # из ноутбука backend не трогаем, иначе пропадут графики inline
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    from . import plots  # noqa: PLC0415

    art = load_artifacts(cfg)
    m, fc = art["metrics"], art["forecast"]
    fig_dir = cfg.reports / f"s3_{cfg.tag}"
    fig_dir.mkdir(parents=True, exist_ok=True)
    figures = {
        "roc_pr": plots.fig_roc_pr(art["pred_holdout"], m["metrics"]),
        "calibration": plots.fig_calibration(m),
        "importance": plots.fig_importance(m),
        "deciles": plots.fig_deciles(m),
        "profit": plots.fig_profit(art["curves"], m),
        "label_lag": plots.fig_label_lag(m),
        "dau_forecast": plots.fig_dau(art["dau"], art["dau_holdout"], art["dau_future"], fc["holdout_start"]),
        "dau_errors": plots.fig_dau_errors(art["dau_holdout"]),
        "eps_forecast": plots.fig_eps(pd.DataFrame({"month_start": art["monthly"]["month_start"],
                                                    "eps": art["monthly"]["eps"]}).query("month_start >= '2015-04-01'"),
                                      art["eps_holdout"], art["eps_future"], fc["eps"]["target"]),
    }
    paths = []
    for name, fig in figures.items():
        p = fig_dir / f"{name}.png"
        fig.savefig(p, dpi=110, bbox_inches="tight")
        plt.close(fig)
        paths.append(p)

    best = m["best"]
    c = campaign(m, cfg)
    flagged_rate = m["thresholds"][best]["profit_opt"]["holdout"]["precision"]
    if flagged_rate is None or pd.isna(flagged_rate):   # прибыльного порога нет — тест планируется на верхних 10 % риска
        flagged_rate = m["thresholds"][best]["budget"]["holdout"]["precision"]
    summary = {
        "churn": {
            "task": {"target": "официальная метка KKBox is_churn: нет новой действующей подписки 30 дней после окончания",
                     "population": "пользователи, у которых подписка заканчивается в месяце метки",
                     "snapshot": "1-е число месяца метки; признаки только по данным до него",
                     "label_sets": LABEL_SETS},
            "sizes": m["sizes"], "churn_rate": m["churn_rate"], "best": best, "runner_up": m["runner_up"],
            "holdout": {k: {key: v.get(key) for key in ("roc_auc", "auc_low", "auc_high", "pr_auc", "brier", "log_loss",
                                                         "mean_pred")} | {"ece": m["calibration"].get(k, {}).get("ece")}
                        for k, v in m["metrics"]["holdout"].items()},
            "valid_auc": {k: v["roc_auc"] for k, v in m["metrics"]["valid"].items()},
            "train_auc": {k: v["roc_auc"] for k, v in m["metrics"]["train"].items()},
            "comparisons": m["comparisons"], "segments": m["segments"],
            "top_features": m["permutation"][:10], "cost": m["cost"],
        },
        "label_lag": [{k: r.get(k) for k in ("key", "label", "known_by", "available_at_prod", "snapshot", "n_train",
                                             "train_churn", "skipped")}
                      | ({"holdout": {key: r["holdout"].get(key) for key in ("roc_auc", "auc_low", "auc_high", "pr_auc",
                                                                             "brier", "mean_pred", "churn_rate")},
                          "ece": r["calibration"]["ece"], "diff_vs_official": r.get("diff_vs_official"),
                          "threshold": r["threshold"]["value"],
                          "at_threshold": {key: r["threshold"]["holdout"][key] for key in
                                           ("flagged_share", "precision", "recall", "profit_per_1000")},
                          "oracle_profit_per_1000": r["oracle"]["profit_per_1000"]} if "holdout" in r else {})
                      for r in m["label_lag"]["scenarios"]],
        "label_lag_only": m["label_lag"].get("lag_only"),
        "cleaning_asof": {"cutoffs": art["transform"]["clean"]["asof"],
                          "by_set": {k: v["cleaning"] for k, v in art["transform"]["features"].items()},
                          "rule_vs_official": {k: v.get("vs_official") for k, v in art["transform"]["features"].items()
                                               if v.get("source") == "rule"}},
        "campaign": c,
        "ab_test": ab_design(c, 0.0 if flagged_rate is None or pd.isna(flagged_rate) else float(flagged_rate)),
        "forecast": {"holdout_start": fc["holdout_start"],
                     "dau": {"metrics": fc["dau"]["metrics"], "base": fc["dau"]["base"] * cfg.scale,
                             "future_by_month": {k: v * cfg.scale for k, v in fc["dau"]["future_by_month"].items()}},
                     "eps": {"metrics": fc["eps"]["metrics"], "rolling_mape_all": fc["eps"]["rolling_mape_all"],
                             "base": fc["eps"]["base"] * cfg.scale, "target": fc["eps"]["target"] * cfg.scale,
                             "future": [{"month": str(r["ds"])[:7], "eps": r["yhat_prophet"] * cfg.scale,
                                         "lower": r["lower"] * cfg.scale, "upper": r["upper"] * cfg.scale}
                                        for r in fc["eps"]["future"]]}},
        "s1_check": s1_consistency(cfg, fc, art["transform"]),
        "run": {"data": cfg.data_mode, "sample_pct": cfg.sample_pct, "python": platform.python_version(),
                "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S")},
    }
    summary_path = cfg.reports / f"summary_s3_{cfg.tag}.json"
    write_json(summary_path, summary)
    md = write_markdown(cfg, art, summary)
    log(f"report: {summary_path.relative_to(cfg.root).as_posix()}, {md.relative_to(cfg.root).as_posix()}, "
        f"графиков {len(paths)} в {fig_dir.relative_to(cfg.root).as_posix()}")
    return {"summary": summary_path.relative_to(cfg.root).as_posix(), "outputs": [summary_path, md, *paths]}


def execute_notebook(cfg: Settings, path: Path = NOTEBOOK) -> None:
    """Выполнить ноутбук PA-S3 от начала до конца и сохранить его с выводами (на месте)."""
    import nbformat  # noqa: PLC0415
    from nbclient import NotebookClient  # noqa: PLC0415

    log(f"ноутбук: выполняю {path.name}…")
    t0 = time.time()
    nb = nbformat.read(path, as_version=4)
    NotebookClient(nb, kernel_name="python3", timeout=None, resources={"metadata": {"path": str(cfg.root)}}).execute()
    nbformat.write(nb, path)
    log(f"ноутбук: сохранён с выводами · {time.time() - t0:,.1f} с")
