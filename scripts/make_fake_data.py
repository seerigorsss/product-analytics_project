#!/usr/bin/env python3
"""Демо-данные со схемой KKBox для смоук-теста ноутбука.

Это НЕ данные KKBox и НЕ материал для сдачи: генератор нужен, чтобы за пару минут
проверить окружение и прогнать ноутбук от начала до конца до скачивания ~30 ГБ.

    python scripts/make_fake_data.py                  # 5 000 пользователей -> data/fake/raw
    python scripts/make_fake_data.py --users 20000    # побольше

Затем запустите ноутбук с переменной окружения KKBOX_DATA=fake (см. README).

Схема файлов и имена столбцов совпадают с соревнованием, в данные специально
заложены дефекты: пропуски пола, нереальный возраст, дубли транзакций и логов,
отрицательные и сверхсуточные total_secs, «вечные» даты окончания, переплаты,
круглосуточные и технические аккаунты, расхождения между v1 и v2.
"""
from __future__ import annotations

import argparse
import base64
from pathlib import Path

import numpy as np
import pandas as pd

START = pd.Timestamp("2015-01-01")
END = pd.Timestamp("2017-03-31")          # конец наблюдаемого окна
SPLIT = pd.Timestamp("2017-02-28")        # граница файлов v1 / v2
SIM_END = pd.Timestamp("2017-05-31")      # моделируем дальше END, чтобы честно разметить отток за март
DAY = pd.Timedelta(days=1)
ROOT = Path(__file__).resolve().parent.parent  # корень репозитория — независимо от того, откуда запущен скрипт

PLANS = [  # (дней, цена по прайсу, вероятность)
    (30, 149, 0.62), (30, 129, 0.10), (30, 99, 0.08), (30, 180, 0.06),
    (7, 35, 0.04), (180, 894, 0.04), (360, 1788, 0.03), (410, 1599, 0.03),
]
AUTO_METHODS, MANUAL_METHODS = [41, 40, 39, 36], [38, 34, 32, 30, 29]


def yyyymmdd(ts: pd.Timestamp) -> int:
    return ts.year * 10_000 + ts.month * 100 + ts.day


def simulate_user(rng: np.random.Generator, reg: pd.Timestamp, is_new: bool):
    """Цепочка транзакций одного пользователя: [(дата, дней, прайс, оплачено, auto, expire, cancel, метод)]."""
    engagement = rng.beta(2, 3)
    payer = rng.random() < (0.62 if is_new else 0.85)
    if not payer:
        return [], engagement
    plan_idx = rng.choice(len(PLANS), p=[p for *_, p in PLANS])
    days, price, _ = PLANS[plan_idx]
    auto = rng.random() < 0.55
    method = int(rng.choice(AUTO_METHODS if auto else MANUAL_METHODS))
    if is_new:
        t = reg + int(rng.geometric(1 / 12)) * DAY
    else:
        t = START + int(rng.integers(0, 75)) * DAY
    txs, expire = [], None
    if is_new and rng.random() < 0.35:                         # пробный период
        trial_days = int(rng.choice([7, 14, 30]))
        expire = t + trial_days * DAY
        txs.append((t, trial_days, 0, 0, int(auto), expire, 0, method))
        t = expire if auto else expire + int(rng.integers(-3, 10)) * DAY
    churn_p = (0.035 if auto else 0.11) * (1.6 - 1.2 * engagement)
    while t <= SIM_END:
        paid = price
        if rng.random() < 0.07:                                  # скидка
            paid = round(price * rng.choice([0.5, 0.67, 0.8]))
        new_expire = (max(expire, t) if expire is not None else t) + days * DAY
        txs.append((t, days, price, paid, int(auto), new_expire, 0, method))
        expire = new_expire
        if auto and rng.random() < 0.02:                         # отмена посреди периода
            c = t + int(rng.integers(1, max(2, days - 1))) * DAY
            txs.append((c, days, price, paid, 0, c + int(rng.integers(0, 3)) * DAY, 1, method))
            expire = None
            t = c + int(rng.integers(45, 300)) * DAY if rng.random() < 0.25 else SIM_END + DAY
            continue
        if rng.random() < churn_p:                               # отток, иногда возврат
            gap = int(rng.integers(45, 300)) if rng.random() < 0.25 else 10_000
            t = expire + gap * DAY
            expire = None
            continue
        if auto and rng.random() < 0.015:                        # отключил автопродление
            auto = False
            method = int(rng.choice(MANUAL_METHODS))
        t = expire if auto else expire + int(rng.integers(-7, 22)) * DAY
    return txs, engagement


def coverage_mask(dates: pd.DatetimeIndex, txs) -> np.ndarray:
    mask = np.zeros(len(dates), dtype=bool)
    for t, *_, expire, cancel, _m in txs:
        if not cancel:
            mask |= (dates >= t) & (dates < expire)
    return mask


def simulate_logs(rng, msno: str, reg: pd.Timestamp, txs, engagement: float, kind: str) -> pd.DataFrame | None:
    first = max(reg, START)
    if first > END:
        return None
    dates = pd.date_range(first, END, freq="D")
    covered = coverage_mask(dates, txs)
    weekend = np.isin(dates.dayofweek, [5, 6])
    p = np.where(covered, 0.05 + 0.8 * engagement, 0.03 * engagement) * np.where(weekend, 1.15, 1.0)
    if kind == "bot":
        p = np.full(len(dates), 0.95)
    active = rng.random(len(dates)) < np.clip(p, 0, 1)
    if not active.any():
        return None
    d = dates[active]
    n = len(d)
    plays = rng.poisson(4 + 45 * engagement, n) + 1
    if kind == "bot":
        plays = rng.integers(350, 450, n)
    shares = rng.dirichlet([1.3, 0.4, 0.3, 0.3, 7.0], n)
    buckets = np.floor(shares * plays[:, None]).astype(int)
    buckets[:, 4] += plays - buckets.sum(axis=1)
    secs = buckets @ np.array([40, 115, 170, 225, 232]) * rng.uniform(0.85, 1.15, n)
    if kind == "bot":
        secs = rng.uniform(83_500, 86_300, n)
    unq = np.maximum(1, np.round(plays * rng.uniform(0.55, 0.95, n))).astype(int)
    df = pd.DataFrame({
        "msno": msno, "date": d.year * 10_000 + d.month * 100 + d.day,
        "num_25": buckets[:, 0], "num_50": buckets[:, 1], "num_75": buckets[:, 2],
        "num_985": buckets[:, 3], "num_100": buckets[:, 4], "num_unq": unq, "total_secs": secs.round(3),
    })
    if kind == "tech":                                            # технический аккаунт: «битые» секунды
        df.loc[rng.random(n) < 0.8, "total_secs"] = -9.223e15
    return df


def churn_labels(tx: pd.DataFrame, month: str) -> pd.DataFrame:
    """Разметка оттока тем же правилом, что в ноутбуке, по полной (до SIM_END) истории."""
    t = tx[(tx.is_cancel == 0)].copy()
    t["td"] = pd.to_datetime(t.transaction_date.astype(str))
    t["ed"] = pd.to_datetime(t.membership_expire_date.astype(str), errors="coerce")
    t = t.dropna(subset=["ed"]).sort_values(["msno", "td", "ed"])
    t["eff"] = t.groupby("msno")["ed"].cummax()
    t["nxt"] = t.groupby("msno")["td"].shift(-1)
    ev = t[t.nxt.isna() | (t.nxt >= t.eff - pd.Timedelta(days=15))].copy()
    ev["churn"] = (ev.nxt.isna() | (ev.nxt > ev.eff + pd.Timedelta(days=30))).astype(int)
    ev = ev[ev.eff.dt.strftime("%Y-%m") == month].sort_values("eff")
    lab = ev.groupby("msno").tail(1)[["msno", "churn"]].rename(columns={"churn": "is_churn"})
    return lab


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--users", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default=str(ROOT / "data" / "fake" / "raw"))
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    n = args.users

    msno = [base64.b64encode(rng.bytes(32)).decode() for _ in range(n)]
    is_new = rng.random(n) < 0.65
    old_span = (pd.Timestamp("2014-12-31") - pd.Timestamp("2004-06-01")).days
    new_span = (pd.Timestamp("2017-03-20") - START).days
    reg = [START + int(rng.integers(0, new_span)) * DAY if new else
           pd.Timestamp("2004-06-01") + int(rng.integers(0, old_span)) * DAY for new in is_new]
    kinds = np.array(["user"] * n, dtype=object)
    kinds[rng.choice(n, 4, replace=False)] = "bot"
    kinds[rng.choice(np.where(kinds == "user")[0], 3, replace=False)] = "tech"

    # ---------- members_v3 ----------
    bd = np.where(rng.random(n) < 0.55, 0, np.clip(rng.normal(28, 8, n), 14, 70).round()).astype(int)
    odd = rng.random(n) < 0.03
    bd[odd] = rng.choice([-38, -1, 1, 3, 105, 931, 1051, 2015], odd.sum())
    gender = np.where(rng.random(n) < 0.55, None, np.where(rng.random(n) < 0.52, "male", "female"))
    members = pd.DataFrame({
        "msno": msno,
        "city": rng.choice(np.arange(1, 23), n, p=np.r_[0.45, np.full(21, 0.55 / 21)]),
        "bd": bd, "gender": gender,
        "registered_via": rng.choice([3, 4, 7, 9, 13], n, p=[0.25, 0.15, 0.35, 0.2, 0.05]),
        "registration_init_time": [yyyymmdd(r) for r in reg],
    })

    # ---------- транзакции и логи ----------
    tx_rows, logs = [], []
    for i in range(n):
        txs, eng = simulate_user(rng, reg[i], bool(is_new[i]))
        for (t, days, price, paid, auto, expire, cancel, method) in txs:
            tx_rows.append((msno[i], method, days, price, paid, auto, yyyymmdd(t), yyyymmdd(expire), cancel))
        lg = simulate_logs(rng, msno[i], reg[i], txs, eng, kinds[i])
        if lg is not None:
            logs.append(lg)
    tx = pd.DataFrame(tx_rows, columns=["msno", "payment_method_id", "payment_plan_days", "plan_list_price",
                                        "actual_amount_paid", "is_auto_renew", "transaction_date",
                                        "membership_expire_date", "is_cancel"])
    labels_feb, labels_mar = churn_labels(tx, "2017-02"), churn_labels(tx, "2017-03")
    for lab in (labels_feb, labels_mar):                      # официальная разметка устроена сложнее нашей
        flip = rng.random(len(lab)) < 0.02
        lab.loc[flip, "is_churn"] = 1 - lab.loc[flip, "is_churn"]

    tx = tx[tx.transaction_date <= yyyymmdd(END)].copy()
    defects = rng.random(len(tx))
    tx.loc[defects < 0.002, "membership_expire_date"] = 19700101
    tx.loc[(defects >= 0.002) & (defects < 0.003), "payment_plan_days"] = 0
    over = (defects >= 0.003) & (defects < 0.004)
    tx.loc[over, "actual_amount_paid"] = tx.loc[over, "plan_list_price"] * 12
    tx = pd.concat([tx, tx.sample(frac=0.005, random_state=1)], ignore_index=True)  # дубли
    v1 = tx[tx.transaction_date <= yyyymmdd(SPLIT)]
    v2 = pd.concat([tx[tx.transaction_date > yyyymmdd(SPLIT)],
                    v1[v1.transaction_date >= 20170225].head(20)])             # пересечение v1 и v2
    v1.sample(frac=1, random_state=2).to_csv(out / "transactions.csv", index=False)
    v2.to_csv(out / "transactions_v2.csv", index=False)

    lg = pd.concat(logs, ignore_index=True)
    r = rng.random(len(lg))
    lg.loc[r < 0.003, "total_secs"] = -9.223e15 * rng.random((r < 0.003).sum())
    lg.loc[(r >= 0.003) & (r < 0.005), "total_secs"] = rng.uniform(1e5, 5e6, ((r >= 0.003) & (r < 0.005)).sum())
    part = lg[(r >= 0.005) & (r < 0.015)].copy()                 # день записан двумя частичными строками
    for col in ["num_25", "num_50", "num_75", "num_985", "num_100", "num_unq"]:
        half = part[col] // 2
        lg.loc[part.index, col] = part[col] - half
        part[col] = half
    part["total_secs"] = (part["total_secs"] * 0.4).round(3)
    exact = lg.sample(frac=0.002, random_state=3)                 # точные дубли
    lg = pd.concat([lg, part, exact], ignore_index=True)
    lg[lg.date <= yyyymmdd(SPLIT)].to_csv(out / "user_logs.csv", index=False)
    lg[lg.date > yyyymmdd(SPLIT)].to_csv(out / "user_logs_v2.csv", index=False)

    members.drop(index=rng.choice(n, int(0.01 * n), replace=False)).to_csv(out / "members_v3.csv", index=False)
    labels_feb.to_csv(out / "train.csv", index=False)
    labels_mar.to_csv(out / "train_v2.csv", index=False)

    print(f"Готово: {out.resolve()}  ·  пользователей {n:,}  ·  транзакций {len(tx):,}  ·  строк логов {len(lg):,}  ·  "
          f"меток {len(labels_feb):,} + {len(labels_mar):,}")
    print("Это демо-данные со схемой KKBox. Чтобы ноутбук их использовал, добавьте в файл .env "
          "в корне проекта строку KKBOX_DATA=fake (см. README, шаг 4).")


if __name__ == "__main__":
    main()
