"""Графики PA-S3: используются этапом report (PNG в reports/) и ноутбуком (те же функции — одни и те же картинки).

Цвета — фиксированная категориальная палитра (слоты 1–3 различимы при дальтонизме всеми парами):
модели ML — синий, оранжевый, бирюзовый; baseline — нейтральные серые; факт — почти чёрный.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

INK, INK_2, GRID = "#191919", "#666666", "#d9d9d9"
COLORS = {"logreg": "#257de0", "random_forest": "#f47230", "xgboost": "#00b894",
          "rule": "#8a8a8a", "majority": "#bdbdbd"}
FC_COLORS = {"y": INK, "prophet": "#257de0", "naive_week": "#f47230", "naive_year": "#00b894",
             "naive_last": "#f47230", "naive_season": "#00b894", "moving_avg": "#f2a600"}
SHORT = {"majority": "самый частый класс", "rule": "правило", "logreg": "LogReg",
         "random_forest": "Random Forest", "xgboost": "XGBoost",
         "prophet": "Prophet", "naive_week": "последняя неделя", "naive_year": "год назад",
         "naive_last": "последний месяц", "naive_season": "месяц год назад", "moving_avg": "скользящее среднее"}


def style() -> None:
    plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
                         "axes.titlesize": 11, "axes.edgecolor": "#9c9c9c", "axes.labelcolor": INK_2,
                         "xtick.color": INK_2, "ytick.color": INK_2, "legend.frameon": False, "lines.linewidth": 2})


def _thousands(ax, axis="y"):
    fmt = mtick.FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", " "))
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


# ───────────────────────── модели оттока ─────────────────────────
def fig_roc_pr(pred: pd.DataFrame, metrics: dict, models=("rule", "logreg", "random_forest", "xgboost")):
    style()
    y = pred["y"].to_numpy()
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    for m in models:
        p = pred[f"p_{m}"].to_numpy()
        fpr, tpr, _ = roc_curve(y, p)
        prec, rec, _ = precision_recall_curve(y, p)
        auc = metrics["holdout"][m]["roc_auc"]
        ap = metrics["holdout"][m]["pr_auc"]
        ls = "--" if m == "rule" else "-"
        ax[0].plot(fpr, tpr, color=COLORS[m], ls=ls, label=f"{SHORT[m]} · {auc:.3f}")
        ax[1].plot(rec, prec, color=COLORS[m], ls=ls, label=f"{SHORT[m]} · {ap:.3f}")
    ax[0].plot([0, 1], [0, 1], color=COLORS["majority"], lw=1.2, ls=":", label="самый частый класс · 0.500")
    ax[1].axhline(y.mean(), color=COLORS["majority"], lw=1.2, ls=":", label=f"доля оттока · {y.mean():.3f}")
    ax[0].set(title="ROC-кривая на отложенной выборке", xlabel="доля ложных срабатываний (FPR)",
              ylabel="доля пойманных ушедших (TPR)")
    ax[1].set(title="Precision–Recall на отложенной выборке", xlabel="recall", ylabel="precision", ylim=(0, 1.02))
    ax[0].legend(title="ROC-AUC", fontsize=8.5, loc="lower right")
    ax[1].legend(title="PR-AUC", fontsize=8.5, loc="upper right")
    fig.tight_layout()
    return fig


def fig_calibration(metrics: dict, models=("rule", "logreg", "random_forest", "xgboost")):
    style()
    bins = {m: metrics["calibration"][m]["bins"] for m in models}
    low = [v for m in models for b in bins[m][:8] for v in (b["mean_pred"], b["churn_rate"])]
    zoom = min(1.0, max(0.02, 1.25 * max(low)))      # первые 8 из 10 корзин — 80 % пользователей
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    for a, lim in zip(ax, (1.0, zoom)):
        for m in models:
            a.plot([b["mean_pred"] for b in bins[m]], [b["churn_rate"] for b in bins[m]], color=COLORS[m],
                   marker="o", ms=5, ls="--" if m == "rule" else "-",
                   label=f"{SHORT[m]} · ECE {metrics['calibration'][m]['ece']:.3f}")
        a.plot([0, lim], [0, lim], color=INK_2, lw=1, ls=":", label="идеальная калибровка")
        a.set(xlim=(0, lim), ylim=(0, lim), xlabel="средний прогноз в корзине", ylabel="фактическая доля оттока")
        a.xaxis.set_major_formatter(mtick.PercentFormatter(1.0))
        a.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    ax[0].set_title("Калибровка: 10 корзин по прогнозу, отложенная выборка")
    ax[1].set_title("То же крупнее: область низких вероятностей")
    ax[0].legend(fontsize=8.5, loc="upper left")
    fig.tight_layout()
    return fig


def fig_importance(metrics: dict, top: int = 15):
    style()
    perm = pd.DataFrame(metrics["permutation"]).head(top).iloc[::-1]
    imp = pd.DataFrame(metrics["importance"]).sort_values("xgb_gain_share", ascending=False).head(top).iloc[::-1]
    best = metrics["best"]
    fig, ax = plt.subplots(1, 2, figsize=(13, 0.32 * top + 1.6))
    ax[0].barh(perm["feature"], perm["auc_drop"], xerr=perm["auc_drop_std"], color=COLORS[best], height=0.62,
               error_kw={"ecolor": INK_2, "lw": 1})
    ax[0].set(title=f"Permutation importance · {SHORT[best]}", xlabel="падение ROC-AUC на отложенной выборке")
    ax[1].barh(imp["feature"], imp["xgb_gain_share"], color=COLORS["xgboost"], height=0.62)
    ax[1].set(title="XGBoost: доля суммарного прироста (gain)", xlabel="доля gain")
    ax[1].xaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    for a in ax:
        a.grid(axis="y", visible=False)
        a.tick_params(axis="y", labelsize=8.5)
    fig.tight_layout()
    return fig


def fig_deciles(metrics: dict):
    style()
    best = metrics["best"]
    dec = pd.DataFrame(metrics["deciles"])
    dec_r = pd.DataFrame(metrics["deciles_rule"])
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    w = 0.4
    x = dec["decile"].to_numpy()
    ax[0].bar(x - w / 2 - 0.01, dec["churn_rate"], width=w, color=COLORS[best], label=SHORT[best])
    ax[0].bar(x + w / 2 + 0.01, dec_r["churn_rate"], width=w, color=COLORS["rule"], label="правило")
    ax[0].axhline(metrics["churn_rate"]["holdout"], color=INK_2, ls=":", lw=1.2, label="в среднем")
    ax[0].set(title="Доля оттока по децилям риска (1 — самый высокий)", xlabel="дециль прогноза", xticks=x)
    ax[0].yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    ax[0].legend(fontsize=8.5)
    for d, label in ((dec, SHORT[best]), (dec_r, "правило")):
        m = best if label != "правило" else "rule"
        ax[1].plot(np.r_[0, d["cum_population"]], np.r_[0, d["cum_churners"]], color=COLORS[m],
                   ls="--" if m == "rule" else "-", marker="o", ms=4, label=label)
    ax[1].plot([0, 1], [0, 1], color=COLORS["majority"], ls=":", lw=1.2, label="случайный выбор")
    ax[1].set(title="Кривая накопленного охвата (gains)", xlabel="доля пользователей, с самых рисковых",
              ylabel="доля пойманных ушедших")
    ax[1].xaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    ax[1].yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    ax[1].legend(fontsize=8.5, loc="lower right")
    fig.tight_layout()
    return fig


def fig_profit(curves: pd.DataFrame, metrics: dict, models=("rule", "logreg", "random_forest", "xgboost")):
    """Слева — прибыль от порога (масштаб по положительной зоне), справа — precision и recall лучшей модели."""
    style()
    best = metrics["best"]
    t_star = metrics["thresholds"][best]["profit_opt"]["valid"]["threshold"]
    t_bayes = metrics["cost"]["bayes_threshold"]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [1.35, 1]})
    for m in models:
        c = curves[curves["model"] == m]
        ax[0].plot(c["threshold"], c["profit_per_1000"], color=COLORS[m], ls="--" if m == "rule" else "-", label=SHORT[m])
    top = max(float(curves["profit_per_1000"].max()), 1.0)
    ax[0].set_ylim(-2.5 * top, 1.25 * top)   # при низком пороге прибыль уходит глубоко в минус — эту часть обрезаем
    ax[0].axhline(0, color=INK_2, lw=1)
    for a in ax:
        if t_star < 1:
            a.axvline(t_star, color=INK, lw=1.2, ls=":")
        a.axvline(t_bayes, color=INK_2, lw=1, ls="-.")
    ax[0].annotate(f"порог по валидации {t_star:.2f}" if t_star < 1 else "прибыльного порога нет",
                   (t_star if t_star < 1 else 0.5, 1.15 * top), fontsize=8.5, color=INK, xytext=(4, 0),
                   textcoords="offset points")
    ax[0].annotate(f"порог Байеса {t_bayes:.2f}", (t_bayes, -2.4 * top), fontsize=8.5, color=INK_2, xytext=(4, 0),
                   textcoords="offset points")
    ax[0].set(title="Ожидаемая прибыль кампании на 1000 пользователей", xlabel="порог вероятности оттока",
              ylabel="ден. ед. на 1000 пользователей")
    _thousands(ax[0])
    ax[0].legend(fontsize=8.5, loc="lower right")
    c = curves[curves["model"] == best]
    ax[1].plot(c["threshold"], c["precision"], color=COLORS[best], label="precision")
    ax[1].plot(c["threshold"], c["recall"], color=COLORS[best], ls="--", label="recall")
    ax[1].plot(c["threshold"], c["flagged_share"], color=INK_2, lw=1.3, ls=":", label="доля в кампании")
    ax[1].set(title=f"{SHORT[best]}: precision, recall и охват от порога", xlabel="порог вероятности оттока", ylim=(0, 1.02))
    ax[1].yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    ax[1].legend(fontsize=8.5, loc="center right")
    fig.tight_layout()
    return fig


LAG_SHORT = {"official": "официальные метки февраля\n(основная схема, ретроспектива)",
             "rule_same_month": "правило PA-S1, февраль\n(смена определения метки)",
             "rule_prod": "правило PA-S1, 1–29 января\n(доступно на 1 марта — прод)"}
LAG_COLORS = {"official": "#8a8a8a", "rule_same_month": "#f2a600", "rule_prod": "#257de0"}
LAG_LEGEND = {"official": "основная", "rule_same_month": "смена определения", "rule_prod": "прод на 1 марта"}


def fig_label_lag(metrics: dict):
    """Лаг меток: качество и калибровка одной и той же модели при разных обучающих метках, проверка — март."""
    style()
    rows = [r for r in metrics["label_lag"]["scenarios"] if "holdout" in r]
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.4), gridspec_kw={"width_ratios": [1.25, 1, 1.1]})
    y = np.arange(len(rows))[::-1]
    for yi, r in zip(y, rows):
        h = r["holdout"]
        ax[0].errorbar(h["roc_auc"], yi, xerr=[[h["roc_auc"] - h.get("auc_low", h["roc_auc"])],
                                               [h.get("auc_high", h["roc_auc"]) - h["roc_auc"]]],
                       fmt="o", color=LAG_COLORS[r["key"]], ms=7, capsize=4, lw=1.6)
        ax[0].annotate(f"{h['roc_auc']:.3f}", (h["roc_auc"], yi), xytext=(0, 8), textcoords="offset points",
                       ha="center", fontsize=8.5, color=INK)
        ax[1].barh(yi, h["pr_auc"], color=LAG_COLORS[r["key"]], height=0.55)
        ax[1].annotate(f"{h['pr_auc']:.3f}", (h["pr_auc"], yi), xytext=(4, 0), textcoords="offset points",
                       va="center", fontsize=8.5, color=INK)
        cal = r["calibration"]
        ax[2].plot([b["mean_pred"] for b in cal["bins"]], [b["churn_rate"] for b in cal["bins"]], marker="o", ms=4,
                   color=LAG_COLORS[r["key"]],
                   label=f"{LAG_LEGEND[r['key']]}: прогноз {cal['mean_pred']:.1%}, факт {cal['churn_rate']:.1%}")
    lo = min(r["holdout"].get("auc_low", r["holdout"]["roc_auc"]) for r in rows)
    hi = max(r["holdout"].get("auc_high", r["holdout"]["roc_auc"]) for r in rows)
    pad = max(0.01, (hi - lo) * 0.6)
    ax[0].set(xlim=(lo - pad, hi + pad), yticks=y, yticklabels=[LAG_SHORT[r["key"]] for r in rows],
              title="ROC-AUC на отложенном марте, 95 % ДИ", xlabel="ROC-AUC")
    ax[0].tick_params(axis="y", labelsize=8.5)
    ax[0].grid(axis="y", visible=False)
    ax[1].set(yticks=y, yticklabels=[], title="PR-AUC на отложенном марте", xlabel="PR-AUC",
              xlim=(0, 1.2 * max(r["holdout"]["pr_auc"] for r in rows)))
    ax[1].grid(axis="y", visible=False)
    lim = max(max(b["mean_pred"], b["churn_rate"]) for r in rows for b in r["calibration"]["bins"])
    ax[2].plot([0, lim], [0, lim], color=INK_2, lw=1, ls=":")
    ax[2].set(title="Калибровка на марте: 10 корзин", xlabel="средний прогноз", ylabel="фактическая доля оттока",
              xlim=(0, lim * 1.02), ylim=(0, lim * 1.02))
    ax[2].xaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    ax[2].yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    ax[2].legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    return fig


# ───────────────────────── прогноз ─────────────────────────
def fig_dau(dau: pd.DataFrame, hold: pd.DataFrame, future: pd.DataFrame, holdout_start: str):
    style()
    s = dau.set_index("log_date")["dau"]
    fig, ax = plt.subplots(2, 1, figsize=(13, 7.6), gridspec_kw={"height_ratios": [1, 1.15]})
    ax[0].plot(s.index, s.values, color="#b3b3b3", lw=0.8, label="DAU, факт по дням")
    ax[0].plot(s.index, s.rolling(7, min_periods=4).mean(), color=INK, lw=1.6, label="DAU, среднее за 7 дней")
    ax[0].plot(hold["ds"], hold["yhat_prophet"], color=FC_COLORS["prophet"], lw=1.6, label="Prophet: проверка")
    ax[0].fill_between(future["ds"], future["lower"], future["upper"], color=FC_COLORS["prophet"], alpha=0.15, lw=0)
    ax[0].plot(future["ds"], future["yhat_prophet"], color=FC_COLORS["prophet"], lw=1.6, ls="--",
               label="Prophet: прогноз на апрель–июнь 2017")
    ax[0].axvspan(pd.Timestamp(holdout_start), hold["ds"].max(), color="#f2a600", alpha=0.12, lw=0)
    ax[0].set_title("DAU: история, отложенный квартал (жёлтая полоса) и прогноз вперёд")
    ax[0].legend(fontsize=8.5, loc="upper left", ncol=2)
    _thousands(ax[0])
    ax[1].plot(hold["ds"], hold["y"], color=INK, lw=2, label="факт")
    ax[1].fill_between(hold["ds"], hold["lower"], hold["upper"], color=FC_COLORS["prophet"], alpha=0.15, lw=0,
                       label="интервал Prophet")
    for k in ("prophet", "naive_week", "naive_year", "moving_avg"):
        ax[1].plot(hold["ds"], hold[f"yhat_{k}"], color=FC_COLORS[k], lw=1.6 if k == "prophet" else 1.3,
                   ls="-" if k == "prophet" else "--", label=SHORT[k])
    hol = hold[hold["holiday_names"].astype(str).str.len() > 0]
    for d in hol["ds"]:
        ax[1].axvline(d, color="#ec4647", alpha=0.18, lw=3)
    ax[1].set_title("Отложенный квартал: факт против прогнозов (красные полосы — праздники Тайваня)")
    ax[1].legend(fontsize=8.5, loc="lower left", ncol=3)
    _thousands(ax[1])
    fig.tight_layout()
    return fig


def fig_dau_errors(hold: pd.DataFrame):
    style()
    fig, ax = plt.subplots(figsize=(13, 3.6))
    for k in ("prophet", "naive_week", "moving_avg"):
        ape = (hold[f"yhat_{k}"] - hold["y"]) / hold["y"]
        ax.plot(hold["ds"], ape, color=FC_COLORS[k], lw=1.6 if k == "prophet" else 1.2,
                ls="-" if k == "prophet" else "--", label=SHORT[k])
    ax.axhline(0, color=INK_2, lw=1)
    for d in hold.loc[hold["holiday_names"].astype(str).str.len() > 0, "ds"]:
        ax.axvline(d, color="#ec4647", alpha=0.18, lw=3)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    ax.set(title="Ошибка прогноза DAU по дням: (прогноз − факт) / факт", ylabel="ошибка")
    ax.legend(fontsize=8.5, loc="upper right", ncol=3)
    fig.tight_layout()
    return fig


def fig_eps(series: pd.DataFrame, hold: pd.DataFrame, future: pd.DataFrame, target: float | None = None):
    style()
    fig, ax = plt.subplots(figsize=(12, 4.4))
    ax.plot(series["month_start"], series["eps"], color=INK, marker="o", ms=4, label="EPS, факт")
    for k in ("prophet", "naive_last", "naive_season", "moving_avg"):
        ax.plot(hold["ds"], hold[f"yhat_{k}"], color=FC_COLORS[k], marker="o", ms=5, lw=1.4,
                ls="-" if k == "prophet" else "--", label=f"{SHORT[k]} (проверка)")
    ax.fill_between(future["ds"], future["lower"], future["upper"], color=FC_COLORS["prophet"], alpha=0.15, lw=0)
    ax.plot(future["ds"], future["yhat_prophet"], color=FC_COLORS["prophet"], marker="s", ms=5, ls=":",
            label="Prophet: прогноз вперёд")
    if target:
        ax.axhline(target, color="#ec4647", lw=1.2, ls="-.", label="цель PA-S1: база +5 %")
    ax.axvspan(hold["ds"].min() - pd.Timedelta(days=15), hold["ds"].max() + pd.Timedelta(days=15),
               color="#f2a600", alpha=0.12, lw=0)
    ax.set_title("North Star EPS по месяцам: проверка на последнем квартале и прогноз на апрель–июнь 2017")
    ax.legend(fontsize=8.2, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=4)
    _thousands(ax)
    fig.tight_layout()
    return fig
