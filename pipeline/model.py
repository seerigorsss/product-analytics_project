"""Этап model: модели оттока, оценка на отложенной выборке, калибровка, важность признаков, порог и цена ошибки.

Схема проверки (зафиксирована до обучения):
  • обучающий месяц (метки 2017-02, срез 2017-02-01) делится случайно 80/20 со стратификацией и сидом:
    80 % — обучение, 20 % — валидация (ранняя остановка XGBoost, выбор лучшей модели, выбор порога);
  • отложенная выборка — следующий месяц (метки 2017-03, срез 2017-03-01). На ней ничего не подбирается,
    только считаются итоговые метрики. Это проверка «вне времени», но ретроспективная: исходы февраля известны
    только к концу марта, а модель применяется 1 марта. Поэтому её оценки — верхняя граница качества в проде.
  • лаг меток (label_lag): лучшая модель с теми же параметрами переобучается на метках, которые были бы известны
    к 1 марта (правило оттока PA-S1, окончания 1–29 января, срез 2017-01-01), и проверяется на тех же мартовских
    метках. Промежуточный сценарий — правило PA-S1 на февральских окончаниях — отделяет эффект определения метки
    (официальная → правило) от эффекта лага (февраль → январь).

Модели: два baseline (самый частый класс; бизнес-правило «ручная оплата / отмена»), логистическая регрессия,
случайный лес, XGBoost. Все случайности — от одного сида config.SEED.
"""
from __future__ import annotations

import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from xgboost import XGBClassifier

from .common import log, read_json, read_parquet, write_json, write_parquet
from .config import (BUDGET_SHARE, HOLDOUT_MONTH, LABEL_SETS, LAG_SCENARIOS, MODEL_PARAMS, PERM_REPEATS, PERM_SAMPLE,
                     RULE_LABEL_SETS, SEED, SENS_SAVE_RATES, SENS_SAVED_MONTHS, TOP_CATEGORIES, TRAIN_MONTH, VALID_SHARE,
                     Settings, cost_model)

MODEL_NAMES = {
    "majority": "Baseline: самый частый класс",
    "rule": "Baseline: правило «ручная оплата / отмена»",
    "logreg": "Логистическая регрессия",
    "random_forest": "Случайный лес",
    "xgboost": "XGBoost",
}
ML_MODELS = ["logreg", "random_forest", "xgboost"]
SEGMENTS = {
    "автопродление": lambda d: d["last_auto_renew"] == 1,
    "ручная оплата": lambda d: d["last_auto_renew"] == 0,
    "без отмены за 30 дней": lambda d: d["cancel_30d"] == 0,
    "активные (≥ 8 дней за 30)": lambda d: d["engaged_last_month"] == 1,
}
PROFILE_COLS = ["last_auto_renew", "cancel_30d", "last_is_cancel", "days_to_expire", "active_30d", "days_since_active",
                "engaged_last_month", "auto_share", "n_churn_past", "last_is_free", "last_discount", "tenure_tx_days"]


def params(cfg: Settings) -> dict:
    return {"seed": SEED, "valid_share": VALID_SHARE, "label_sets": LABEL_SETS, "rule_label_sets": RULE_LABEL_SETS,
            "lag_scenarios": LAG_SCENARIOS, "top": TOP_CATEGORIES,
            "models": MODEL_PARAMS, "cost": cost_model(), "budget": BUDGET_SHARE, "perm": [PERM_SAMPLE, PERM_REPEATS],
            "sens": [SENS_SAVE_RATES, SENS_SAVED_MONTHS], "threads": cfg.threads}


# ───────────────────────── признаки → матрица ─────────────────────────
class Encoder:
    """Числовые признаки как есть (NaN сохраняются), категории — one-hot по самым частым значениям обучения."""

    def __init__(self, spec: list[dict]):
        self.spec = spec
        self.kinds = {f["name"]: f["kind"] for f in spec}
        self.numeric = [f["name"] for f in spec if f["kind"] != "cat"]
        self.categorical = [f["name"] for f in spec if f["kind"] == "cat"]
        self.levels: dict[str, list[str]] = {}

    def fit(self, df: pd.DataFrame) -> "Encoder":
        for col in self.categorical:
            vc = df[col].astype("string").fillna("NA").value_counts()
            vc = vc[vc.index != "NA"]
            self.levels[col] = list(vc.index[: TOP_CATEGORIES.get(col, 8)])
        return self

    @property
    def columns(self) -> list[str]:
        cols = list(self.numeric)
        for col in self.categorical:
            cols += [f"{col}={v}" for v in self.levels[col]] + [f"{col}=other", f"{col}=NA"]
        return cols

    @property
    def groups(self) -> dict[str, list[int]]:
        """Исходный признак → номера столбцов матрицы (для группового permutation importance)."""
        idx = {c: i for i, c in enumerate(self.columns)}
        out = {c: [idx[c]] for c in self.numeric}
        for col in self.categorical:
            out[col] = [i for c, i in idx.items() if c.startswith(f"{col}=")]
        return out

    def kind_of(self, column: str) -> str:
        return "onehot" if "=" in column else self.kinds[column]

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        parts = [df[self.numeric].astype("float32").reset_index(drop=True)]
        for col in self.categorical:
            s = df[col].astype("string").fillna("NA").reset_index(drop=True)
            block = {f"{col}={v}": (s == v) for v in self.levels[col]}
            block[f"{col}=other"] = ~s.isin(self.levels[col]) & (s != "NA")
            block[f"{col}=NA"] = s == "NA"
            parts.append(pd.DataFrame(block).astype("float32"))
        return pd.concat(parts, axis=1)[self.columns]


def log1p_clip(x):
    return np.log1p(np.clip(x, 0, None))


def make_logreg(enc: Encoder) -> Pipeline:
    cols = enc.columns
    skew = [c for c in cols if enc.kind_of(c) == "skew"]
    num = [c for c in cols if enc.kind_of(c) == "num"]
    binary = [c for c in cols if enc.kind_of(c) == "bin"]
    onehot = [c for c in cols if enc.kind_of(c) == "onehot"]
    pre = ColumnTransformer([
        ("skew", Pipeline([("log1p", FunctionTransformer(log1p_clip, feature_names_out="one-to-one")),
                           ("imp", SimpleImputer(strategy="median", add_indicator=True))]), skew),
        ("num", SimpleImputer(strategy="median", add_indicator=True), num),
        ("bin", SimpleImputer(strategy="constant", fill_value=0, add_indicator=True), binary),
        ("oh", "passthrough", onehot),
    ], verbose_feature_names_out=False)
    return Pipeline([("pre", pre), ("scale", StandardScaler()),
                     ("clf", LogisticRegression(**MODEL_PARAMS["logreg"], random_state=SEED))])


def rule_score(df: pd.DataFrame) -> np.ndarray:
    """Бизнес-правило без обучения: 2 балла за отмену за 30 дней, 1 — за ручную оплату (нет истории — тоже риск)."""
    manual = (1 - df["last_auto_renew"].fillna(0)).to_numpy(float)
    return 2 * df["cancel_30d"].to_numpy(float) + manual


# ───────────────────────── метрики ─────────────────────────
def delong(y: np.ndarray, preds: dict[str, np.ndarray]) -> tuple[dict, np.ndarray, list[str]]:
    """Быстрый DeLong (Sun & Xu, 2014): AUC всех моделей и их ковариационная матрица на одной выборке."""
    names = list(preds)
    pos, neg = y == 1, y == 0
    m, n = int(pos.sum()), int(neg.sum())
    v01, v10, aucs = [], [], {}
    for name in names:
        p = preds[name]
        tz = rankdata(p)
        tx, ty = rankdata(p[pos]), rankdata(p[neg])
        aucs[name] = (tz[pos].sum() - m * (m + 1) / 2) / (m * n)
        v01.append((tz[pos] - tx) / n)
        v10.append(1.0 - (tz[neg] - ty) / m)
    s = np.atleast_2d(np.cov(np.array(v01))) / m + np.atleast_2d(np.cov(np.array(v10))) / n
    return aucs, s, names


def auc_table(y: np.ndarray, preds: dict[str, np.ndarray]) -> dict:
    aucs, s, names = delong(y, preds)
    out = {}
    for i, name in enumerate(names):
        se = float(np.sqrt(max(s[i, i], 0)))
        out[name] = {"auc": float(aucs[name]), "auc_low": float(aucs[name] - 1.96 * se),
                     "auc_high": float(aucs[name] + 1.96 * se), "auc_se": se}
    return out, s, names


def delong_diff(y, preds, a: str, b: str) -> dict:
    from statistics import NormalDist  # noqa: PLC0415

    aucs, s, names = delong(y, {a: preds[a], b: preds[b]})
    var = s[0, 0] + s[1, 1] - 2 * s[0, 1]
    diff = aucs[a] - aucs[b]
    se = float(np.sqrt(max(var, 1e-18)))
    z = diff / se
    return {"a": a, "b": b, "diff": float(diff), "low": float(diff - 1.96 * se), "high": float(diff + 1.96 * se),
            "z": float(z), "p": float(2 * (1 - NormalDist().cdf(abs(z))))}


def calibration(y: np.ndarray, p: np.ndarray, bins: int = 10) -> dict:
    """Калибровка по квантильным корзинам прогноза: средний прогноз против фактической доли оттока."""
    order = np.argsort(p, kind="stable")
    chunks = np.array_split(order, bins)
    rows = [{"mean_pred": float(p[c].mean()), "churn_rate": float(y[c].mean()), "n": int(len(c))} for c in chunks if len(c)]
    ece = sum(r["n"] * abs(r["mean_pred"] - r["churn_rate"]) for r in rows) / len(p)
    return {"bins": rows, "ece": float(ece), "mean_pred": float(p.mean()), "churn_rate": float(y.mean())}


def basic_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    single_class = len(np.unique(y)) < 2
    pc = np.clip(p, 1e-6, 1 - 1e-6)
    return {"n": int(len(y)), "churn_rate": float(y.mean()),
            "roc_auc": float("nan") if single_class else float(roc_auc_score(y, p)),
            "pr_auc": float("nan") if single_class else float(average_precision_score(y, p)),
            "brier": float(brier_score_loss(y, pc)), "log_loss": float(log_loss(y, pc, labels=[0, 1])),
            "mean_pred": float(p.mean())}


def at_threshold(y: np.ndarray, p: np.ndarray, t: float, cost: dict) -> dict:
    flag = p >= t
    tp = int((flag & (y == 1)).sum())
    fp = int((flag & (y == 0)).sum())
    fn = int((~flag & (y == 1)).sum())
    tn = int((~flag & (y == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * precision * recall / (precision + recall) if tp else 0.0
    profit = tp * cost["tp_gain"] - fp * cost["fp_cost"]
    return {"threshold": float(t), "flagged": int(flag.sum()), "flagged_share": float(flag.mean()),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": precision, "recall": recall, "f1": f1,
            "profit": float(profit), "profit_per_1000": float(1000 * profit / len(y)),
            "fp_spend": float(fp * cost["fp_cost"]), "fn_lost": float(fn * cost["fn_cost"])}


def profit_curve(y: np.ndarray, p: np.ndarray, cost: dict, grid: np.ndarray | None = None) -> pd.DataFrame:
    """Ожидаемая прибыль кампании при каждом пороге: TP · выгода − FP · цена ложного срабатывания."""
    grid = np.round(np.linspace(0.0, 1.0, 1001), 3) if grid is None else grid
    order = np.argsort(-p, kind="stable")
    ps, ys = p[order], y[order]
    cum_tp = np.concatenate([[0], np.cumsum(ys)])
    cum_n = np.arange(len(ps) + 1)
    k = np.searchsorted(-ps, -grid, side="right")   # сколько прогнозов ≥ порога
    tp = cum_tp[k]
    fp = cum_n[k] - tp
    total_pos = ys.sum()
    return pd.DataFrame({"threshold": grid, "flagged_share": k / len(ps), "tp": tp, "fp": fp,
                         "precision": np.where(k > 0, tp / np.maximum(k, 1), np.nan),
                         "recall": tp / max(total_pos, 1),
                         "profit_per_1000": 1000 * (tp * cost["tp_gain"] - fp * cost["fp_cost"]) / len(ps)})


def at_top_share(y: np.ndarray, p: np.ndarray, share: float, cost: dict, rng) -> dict:
    """Порог «по бюджету»: контактируем долю share пользователей с наибольшим риском (равные оценки — случайно)."""
    k = int(round(share * len(p)))
    order = np.lexsort((rng.random(len(p)), -p))
    flag = np.zeros(len(p), bool)
    flag[order[:k]] = True
    out = at_threshold(y, flag.astype(float), 0.5, cost)
    out["threshold"] = float(p[order[k - 1]]) if k else float("nan")
    return out


def best_threshold(y, p, cost) -> float:
    curve = profit_curve(y, p, cost)
    best = curve.loc[curve["profit_per_1000"].idxmax()]
    return float(best["threshold"]) if best["profit_per_1000"] > 0 else 1.0


def deciles(y: np.ndarray, p: np.ndarray, rng) -> list[dict]:
    order = np.lexsort((rng.random(len(p)), -p))   # равные оценки (у правила их много) — в случайном порядке
    chunks = np.array_split(order, 10)
    total_pos, rows, cum = y.sum(), [], 0
    base = y.mean()
    for i, c in enumerate(chunks, start=1):
        cum += y[c].sum()
        rows.append({"decile": i, "n": int(len(c)), "churners": int(y[c].sum()), "churn_rate": float(y[c].mean()),
                     "lift": float(y[c].mean() / base) if base else float("nan"),
                     "min_score": float(p[c].min()), "max_score": float(p[c].max()),
                     "cum_population": float(sum(len(x) for x in chunks[:i]) / len(y)),
                     "cum_churners": float(cum / total_pos) if total_pos else float("nan")})
    return rows


def permutation_importance(predict, X: np.ndarray, y: np.ndarray, groups: dict[str, list[int]], rng) -> list[dict]:
    """Падение ROC-AUC на отложенной выборке, если перемешать признак (one-hot категории — целым блоком)."""
    base = roc_auc_score(y, predict(X))
    rows = []
    for name, cols in groups.items():
        drops = []
        for _ in range(PERM_REPEATS):
            Xp = X.copy()
            Xp[:, cols] = X[rng.permutation(len(X))][:, cols]
            drops.append(base - roc_auc_score(y, predict(Xp)))
        rows.append({"feature": name, "auc_drop": float(np.mean(drops)), "auc_drop_std": float(np.std(drops))})
    return sorted(rows, key=lambda r: -r["auc_drop"])


# ───────────────────────── лаг меток ─────────────────────────
def fit_predict(name: str, spec: list[dict], tr: pd.DataFrame, va: pd.DataFrame, hold: pd.DataFrame,
                threads: int) -> tuple[np.ndarray, np.ndarray, dict]:
    """Та же модель и те же параметры, что в основной схеме, на другом обучающем наборе: прогнозы валидации и отложенной."""
    enc = Encoder(spec).fit(tr)
    y_tr, y_va = tr["y"].to_numpy(int), va["y"].to_numpy(int)
    X_tr_df, X_va_df, X_ho_df = enc.transform(tr), enc.transform(va), enc.transform(hold)
    info = {}
    if name == "logreg":
        mdl = make_logreg(enc).fit(X_tr_df, y_tr)
        return mdl.predict_proba(X_va_df)[:, 1], mdl.predict_proba(X_ho_df)[:, 1], info
    X_tr, X_va, X_ho = (d.to_numpy(np.float32) for d in (X_tr_df, X_va_df, X_ho_df))
    if name == "random_forest":
        mdl = RandomForestClassifier(**MODEL_PARAMS["random_forest"], n_jobs=threads, random_state=SEED).fit(X_tr, y_tr)
    else:
        mdl = XGBClassifier(**MODEL_PARAMS["xgboost"], tree_method="hist", eval_metric="auc", random_state=SEED,
                            n_jobs=threads)
        mdl.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        info["best_iteration"] = int(mdl.best_iteration + 1)
    return mdl.predict_proba(X_va)[:, 1], mdl.predict_proba(X_ho)[:, 1], info


def label_lag(cfg: Settings, best: str, spec: list[dict], hold: pd.DataFrame, main: dict, cost: dict) -> dict:
    """Насколько оценка качества зависит от того, какие метки доступны на дату прогноза.

    Для каждого обучающего набора из LAG_SCENARIOS: лучшая модель с теми же параметрами, 80/20 с тем же сидом,
    порог — по прибыли на своей валидации (как сделали бы в проде), проверка — на официальных метках марта."""
    tdir = cfg.s3 / "transform"
    y_ho = hold["y"].to_numpy(int)
    preds_ho, rows = {}, []
    for key, sc in LAG_SCENARIOS.items():
        row = {"key": key, **sc, "model": best}
        if key == "official":
            p_va, p_ho, y_va = main["p_va"], main["p_ho"], main["y_va"]
            row.update(n_train=main["n_train"], train_churn=main["train_churn"], snapshot=LABEL_SETS[TRAIN_MONTH]["snapshot"],
                       best_iteration=main.get("best_iteration"))
        else:
            path = tdir / f"{sc['features']}.parquet"
            full = read_parquet(path) if path.is_file() else pd.DataFrame()
            if len(full) < 50 or full["y"].nunique() < 2:
                rows.append({**row, "skipped": f"мало данных в {path.name}: {len(full)} строк"})
                log(f"model: лаг меток — сценарий {key} пропущен ({len(full)} строк)")
                continue
            tr, va = train_test_split(full, test_size=VALID_SHARE, stratify=full["y"], random_state=SEED)
            tr, va = tr.reset_index(drop=True), va.reset_index(drop=True)
            t0 = time.time()
            p_va, p_ho, info = fit_predict(best, spec, tr, va, hold, cfg.threads)
            y_va = va["y"].to_numpy(int)
            row.update(n_train=len(tr), train_churn=float(tr["y"].mean()), snapshot=str(full["snapshot"].iloc[0])[:10],
                       fit_seconds=time.time() - t0, **info)
            log(f"model: лаг меток — {key}: обучение {len(tr):,} (отток {tr['y'].mean():.3f}) · "
                f"ROC-AUC на отложенной {roc_auc_score(y_ho, p_ho):.4f} · {time.time() - t0:.1f} с")
        preds_ho[key] = p_ho
        t_star = best_threshold(y_va, p_va, cost)
        row.update(holdout=basic_metrics(y_ho, p_ho), calibration=calibration(y_ho, p_ho),
                   valid=basic_metrics(y_va, p_va),
                   threshold={"value": t_star, "holdout": at_threshold(y_ho, p_ho, t_star, cost)},
                   bayes=at_threshold(y_ho, p_ho, cost["bayes_threshold"], cost),
                   oracle=at_threshold(y_ho, p_ho, best_threshold(y_ho, p_ho, cost), cost))
        rows.append(row)
    if preds_ho:
        auc_ho, _, _ = auc_table(y_ho, preds_ho)
        for row in rows:
            if row["key"] in auc_ho:
                row["holdout"].update(auc_ho[row["key"]])
                if row["key"] != "official" and "official" in preds_ho:
                    row["diff_vs_official"] = delong_diff(y_ho, preds_ho, row["key"], "official")
        if {"rule_same_month", "rule_prod"} <= set(preds_ho):
            lag_only = delong_diff(y_ho, preds_ho, "rule_prod", "rule_same_month")
        else:
            lag_only = None
    else:
        lag_only = None
    return {"model": best, "scenarios": rows, "lag_only": lag_only}


# ───────────────────────── этап ─────────────────────────
def run(cfg: Settings, out_dir: Path) -> dict:
    tdir = cfg.s3 / "transform"
    spec = read_json(tdir / "feature_spec.json")["features"]
    full = read_parquet(tdir / f"features_{TRAIN_MONTH}.parquet")
    hold = read_parquet(tdir / f"features_{HOLDOUT_MONTH}.parquet")
    tr, va = train_test_split(full, test_size=VALID_SHARE, stratify=full["y"], random_state=SEED)
    tr, va = tr.reset_index(drop=True), va.reset_index(drop=True)
    y_tr, y_va, y_ho = (d["y"].to_numpy(int) for d in (tr, va, hold))
    log(f"model: обучение {len(tr):,} · валидация {len(va):,} · отложенная {len(hold):,} "
        f"(отток {y_tr.mean():.3f} / {y_va.mean():.3f} / {y_ho.mean():.3f})")

    enc = Encoder(spec).fit(tr)
    X_tr_df, X_va_df, X_ho_df = enc.transform(tr), enc.transform(va), enc.transform(hold)
    X_tr, X_va, X_ho = (d.to_numpy(np.float32) for d in (X_tr_df, X_va_df, X_ho_df))
    cols = enc.columns

    preds = {"valid": {}, "holdout": {}, "train": {}}
    fit_seconds, models = {}, {}
    rng_tr = np.random.default_rng(SEED)
    tr_eval = rng_tr.choice(len(tr), size=min(len(tr), 200_000), replace=False)  # подвыборка обучения для train-AUC

    # baseline 1: самый частый класс — вероятность = доля оттока в обучении
    base_rate = float(y_tr.mean())
    for part, n in (("valid", len(va)), ("holdout", len(hold)), ("train", len(tr_eval))):
        preds[part]["majority"] = np.full(n, base_rate)
    # baseline 2: правило → вероятность = доля оттока в ячейке правила на обучении
    rule_tr = rule_score(tr)
    lookup = pd.Series(y_tr).groupby(rule_tr).mean().to_dict()
    for part, d in (("valid", va), ("holdout", hold), ("train", tr.iloc[tr_eval])):
        preds[part]["rule"] = np.array([lookup.get(s, base_rate) for s in rule_score(d)], dtype=float)
    rule_cells = (pd.DataFrame({"score": rule_tr, "y": y_tr}).groupby("score")["y"].agg(["size", "mean"])
                  .reset_index().rename(columns={"size": "n", "mean": "churn_rate"}).to_dict("records"))

    # логистическая регрессия
    t0 = time.time()
    lr = make_logreg(enc).fit(X_tr_df, y_tr)
    fit_seconds["logreg"] = time.time() - t0
    models["logreg"] = lr
    for part, X in (("valid", X_va_df), ("holdout", X_ho_df), ("train", X_tr_df.iloc[tr_eval])):
        preds[part]["logreg"] = lr.predict_proba(X)[:, 1]
    log(f"model: логистическая регрессия · {fit_seconds['logreg']:.1f} с")

    # случайный лес (пропуски sklearn обрабатывает сам)
    t0 = time.time()
    rf = RandomForestClassifier(**MODEL_PARAMS["random_forest"], n_jobs=cfg.threads, random_state=SEED).fit(X_tr, y_tr)
    fit_seconds["random_forest"] = time.time() - t0
    models["random_forest"] = rf
    for part, X in (("valid", X_va), ("holdout", X_ho), ("train", X_tr[tr_eval])):
        preds[part]["random_forest"] = rf.predict_proba(X)[:, 1]
    log(f"model: случайный лес · {fit_seconds['random_forest']:.1f} с")

    # XGBoost с ранней остановкой по валидации
    t0 = time.time()
    xgb = XGBClassifier(**MODEL_PARAMS["xgboost"], tree_method="hist", eval_metric="auc", random_state=SEED,
                        n_jobs=cfg.threads)
    xgb.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    fit_seconds["xgboost"] = time.time() - t0
    models["xgboost"] = xgb
    for part, X in (("valid", X_va), ("holdout", X_ho), ("train", X_tr[tr_eval])):
        preds[part]["xgboost"] = xgb.predict_proba(X)[:, 1]
    log(f"model: XGBoost · {fit_seconds['xgboost']:.1f} с · деревьев {xgb.best_iteration + 1}")

    # ── метрики: обучение (переобучение?), валидация (выбор), отложенная (итог) ──
    metrics = {part: {name: basic_metrics(y, preds[part][name]) for name in MODEL_NAMES}
               for part, y in (("train", y_tr[tr_eval]), ("valid", y_va), ("holdout", y_ho))}
    auc_ho, cov_ho, _ = auc_table(y_ho, preds["holdout"])
    for name in MODEL_NAMES:
        metrics["holdout"][name].update(auc_ho[name])
    best = max(ML_MODELS, key=lambda m: metrics["valid"][m]["roc_auc"])   # выбор — по валидации, не по отложенной
    runner_up = max((m for m in ML_MODELS if m != best), key=lambda m: metrics["valid"][m]["roc_auc"])
    comparisons = [delong_diff(y_ho, preds["holdout"], best, other) for other in MODEL_NAMES if other != best]
    log(f"model: лучшая по валидации — {MODEL_NAMES[best]}, ROC-AUC на отложенной "
        f"{metrics['holdout'][best]['roc_auc']:.4f} (правило {metrics['holdout']['rule']['roc_auc']:.4f})")

    calib = {name: calibration(y_ho, preds["holdout"][name]) for name in ["rule", *ML_MODELS]}

    # ── порог и цена ошибки: порог выбирается на валидации, проверяется на отложенной ──
    cost = cost_model()
    thresholds, curves = {}, {}
    for name in ["rule", *ML_MODELS]:
        t_star = best_threshold(y_va, preds["valid"][name], cost)
        thresholds[name] = {
            "profit_opt": {"valid": at_threshold(y_va, preds["valid"][name], t_star, cost),
                           "holdout": at_threshold(y_ho, preds["holdout"][name], t_star, cost)},
            "bayes": {"holdout": at_threshold(y_ho, preds["holdout"][name], cost["bayes_threshold"], cost)},
            "budget": {"holdout": at_top_share(y_ho, preds["holdout"][name], BUDGET_SHARE, cost,
                                               np.random.default_rng(SEED + 2))},
            "oracle_holdout": at_threshold(y_ho, preds["holdout"][name], best_threshold(y_ho, preds["holdout"][name], cost), cost),
        }
        curves[name] = profit_curve(y_ho, preds["holdout"][name], cost)
    everyone = at_threshold(y_ho, np.ones(len(y_ho)), 0.5, cost)
    t_best = thresholds[best]["profit_opt"]["valid"]["threshold"]

    sensitivity = []
    for r in SENS_SAVE_RATES:
        for months in SENS_SAVED_MONTHS:
            c = cost_model(save_rate=r, saved_months=months)
            t = best_threshold(y_va, preds["valid"][best], c)
            h = at_threshold(y_ho, preds["holdout"][best], t, c)
            sensitivity.append({"save_rate": r, "saved_months": months, "fp_cost": c["fp_cost"], "tp_gain": c["tp_gain"],
                                "threshold": t, "flagged_share": h["flagged_share"], "precision": h["precision"],
                                "recall": h["recall"], "profit_per_1000": h["profit_per_1000"]})

    # ── интерпретация: децили, сегменты, профиль срабатываний ──
    p_best = preds["holdout"][best]
    seg_auc = []
    for seg, rule in SEGMENTS.items():
        mask = rule(hold).fillna(False).to_numpy(bool)
        ys = y_ho[mask]
        row = {"segment": seg, "n": int(mask.sum()), "churn_rate": float(ys.mean()) if mask.any() else float("nan")}
        for name in ["rule", "logreg", best]:
            row[name] = float(roc_auc_score(ys, preds["holdout"][name][mask])) if len(np.unique(ys)) == 2 else float("nan")
        seg_auc.append(row)
    flag = p_best >= t_best
    profile = []
    for col in PROFILE_COLS:
        profile.append({"feature": col, "flagged": float(hold.loc[flag, col].mean()) if flag.any() else float("nan"),
                        "not_flagged": float(hold.loc[~flag, col].mean()) if (~flag).any() else float("nan"),
                        "all": float(hold[col].mean())})
    profile.append({"feature": "доля оттока (факт)", "flagged": float(y_ho[flag].mean()) if flag.any() else float("nan"),
                    "not_flagged": float(y_ho[~flag].mean()) if (~flag).any() else float("nan"), "all": float(y_ho.mean())})
    profile.append({"feature": "пользователей", "flagged": int(flag.sum()), "not_flagged": int((~flag).sum()),
                    "all": int(len(flag))})

    # ── важность признаков ──
    groups = enc.groups
    gain = xgb.get_booster().get_score(importance_type="total_gain")
    gain_by_col = np.array([gain.get(f"f{i}", 0.0) for i in range(len(cols))])
    rf_imp = rf.feature_importances_
    lr_names = list(lr.named_steps["pre"].get_feature_names_out())
    lr_coef = dict(zip(lr_names, lr.named_steps["clf"].coef_[0]))
    importance = []
    for feat, idx in groups.items():
        coef_main = lr_coef.get(feat, np.nan) if len(idx) == 1 else np.nan
        coef_abs = (abs(coef_main) if not np.isnan(coef_main)
                    else max((abs(v) for k, v in lr_coef.items() if k.startswith(f"{feat}=")), default=np.nan))
        importance.append({"feature": feat, "xgb_gain": float(gain_by_col[idx].sum()), "rf_impurity": float(rf_imp[idx].sum()),
                           "logreg_coef": float(coef_main), "logreg_abs": float(coef_abs)})
    imp = pd.DataFrame(importance)
    imp["xgb_gain_share"] = imp["xgb_gain"] / max(imp["xgb_gain"].sum(), 1e-12)
    rng_perm = np.random.default_rng(SEED + 1)
    sample = rng_perm.choice(len(hold), size=min(len(hold), PERM_SAMPLE), replace=False)
    predict_best = {"logreg": lambda X: lr.predict_proba(pd.DataFrame(X, columns=cols))[:, 1],
                    "random_forest": lambda X: rf.predict_proba(X)[:, 1],
                    "xgboost": lambda X: xgb.predict_proba(X)[:, 1]}[best]
    t0 = time.time()
    perm = permutation_importance(predict_best, X_ho[sample], y_ho[sample], groups, rng_perm)
    log(f"model: permutation importance ({MODEL_NAMES[best]}, {len(sample):,} строк) · {time.time() - t0:.1f} с")
    lr_coefs = sorted(({"column": k, "coef": float(v)} for k, v in lr_coef.items()), key=lambda r: -abs(r["coef"]))

    # ── лаг меток: что модель могла бы знать на 1 марта ──
    t0 = time.time()
    lag = label_lag(cfg, best, spec, hold, {"p_va": preds["valid"][best], "p_ho": preds["holdout"][best], "y_va": y_va,
                                            "n_train": len(tr), "train_churn": float(y_tr.mean()),
                                            "best_iteration": int(xgb.best_iteration + 1) if best == "xgboost" else None},
                    cost)
    log(f"model: лаг меток · {time.time() - t0:.1f} с")

    # ── сохранение ──
    models_dir = out_dir / "models"
    models_dir.mkdir(exist_ok=True)
    joblib.dump({"encoder": enc, "rule_lookup": lookup, "base_rate": base_rate, "columns": cols},
                models_dir / "preprocessing.joblib")
    for name, mdl in models.items():
        joblib.dump(mdl, models_dir / f"{name}.joblib", compress=3)
    pv = pd.DataFrame({"uid": va["uid"], "y": y_va, **{f"p_{k}": v for k, v in preds["valid"].items()}})
    ph = pd.DataFrame({"uid": hold["uid"], "y": y_ho, **{f"p_{k}": v for k, v in preds["holdout"].items()}})
    write_parquet(pv, out_dir / "predictions_valid.parquet")
    write_parquet(ph, out_dir / "predictions_holdout.parquet")
    curve_df = pd.concat([c.assign(model=m) for m, c in curves.items()], ignore_index=True)
    write_parquet(curve_df, out_dir / "profit_curves_holdout.parquet")
    imp.to_csv(out_dir / "feature_importance.csv", index=False)

    result = {
        "train_month": TRAIN_MONTH, "holdout_month": HOLDOUT_MONTH, "seed": SEED,
        "sizes": {"train": len(tr), "valid": len(va), "holdout": len(hold)},
        "churn_rate": {"train": float(y_tr.mean()), "valid": float(y_va.mean()), "holdout": float(y_ho.mean())},
        "n_features": len(enc.numeric) + len(enc.categorical), "n_columns": len(cols),
        "categories": enc.levels, "model_names": MODEL_NAMES, "best": best, "runner_up": runner_up,
        "fit_seconds": fit_seconds, "xgb_best_iteration": int(xgb.best_iteration + 1),
        "metrics": metrics, "comparisons": comparisons, "calibration": calib, "rule_cells": rule_cells,
        "cost": cost, "thresholds": thresholds, "contact_everyone": everyone, "sensitivity": sensitivity,
        "segments": seg_auc, "profile": profile, "deciles": deciles(y_ho, p_best, np.random.default_rng(SEED + 3)),
        "deciles_rule": deciles(y_ho, preds["holdout"]["rule"], np.random.default_rng(SEED + 3)),
        "importance": imp.sort_values("xgb_gain", ascending=False).to_dict("records"),
        "permutation": perm, "logreg_coefficients": lr_coefs[:40],
        "label_lag": lag,
    }
    write_json(out_dir / "metrics.json", result)
    outputs = [out_dir / "metrics.json", out_dir / "predictions_valid.parquet", out_dir / "predictions_holdout.parquet",
               out_dir / "profit_curves_holdout.parquet", out_dir / "feature_importance.csv",
               models_dir / "preprocessing.joblib", *[models_dir / f"{m}.joblib" for m in models]]
    return {"best": best, "holdout_auc": metrics["holdout"][best]["roc_auc"],
            "rule_auc": metrics["holdout"]["rule"]["roc_auc"], "threshold": t_best, "outputs": outputs}
