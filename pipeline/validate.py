"""Этап validate: проверки рабочего слоя перед расчётами.

Критическая проверка (severity = error) останавливает пайплайн: дальше считать бессмысленно.
Предупреждения (warning) попадают в отчёт. Результат — validation.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .common import connect, log, write_json
from .config import END, LABEL_SETS, MONTHS, START, Settings


class ValidationError(RuntimeError):
    pass


def params(cfg: Settings) -> dict:
    return {"label_sets": LABEL_SETS, "window": [START, END]}


def run(cfg: Settings, out_dir: Path) -> dict:
    con = connect(cfg)
    P = cfg.proc.as_posix()
    con.execute(f"CREATE VIEW members_raw AS SELECT * FROM read_parquet('{P}/members.parquet')")
    con.execute(f"CREATE VIEW transactions_raw AS SELECT * FROM read_parquet('{P}/transactions.parquet')")
    con.execute(f"CREATE VIEW labels AS SELECT * FROM read_parquet('{P}/labels.parquet')")
    con.execute(f"CREATE VIEW user_daily_raw AS SELECT * FROM read_parquet('{P}/user_daily/*/*.parquet', hive_partitioning = false)")
    one = lambda sql: con.execute(sql).fetchone()[0]  # noqa: E731

    checks = []

    def check(name: str, ok: bool, value, severity: str = "error", note: str = ""):
        checks.append({"check": name, "ok": bool(ok), "value": value, "severity": severity, "note": note})

    meta = json.loads((cfg.proc / "build_meta.json").read_text(encoding="utf-8")) if (cfg.proc / "build_meta.json").exists() else {}

    n_members = one("SELECT COUNT(*) FROM members_raw")
    n_tx = one("SELECT COUNT(*) FROM transactions_raw")
    n_days = one("SELECT COUNT(*) FROM user_daily_raw")
    check("members: есть строки", n_members > 0, n_members)
    check("transactions: есть строки", n_tx > 0, n_tx)
    check("user_daily: есть строки", n_days > 0, n_days)
    if meta:
        check("uid = hash(msno) без коллизий", meta.get("msno_distinct") == meta.get("uid_distinct"),
              {"msno": meta.get("msno_distinct"), "uid": meta.get("uid_distinct")})

    tx_min, tx_max = con.execute("SELECT MIN(transaction_date), MAX(transaction_date) FROM transactions_raw "
                                 f"WHERE transaction_date BETWEEN DATE '{START}' AND DATE '{END}'").fetchone()
    check("транзакции покрывают окно 2015-01…2017-03",
          tx_min is not None and pd.Timestamp(tx_min) <= pd.Timestamp(START) + pd.Timedelta(days=31)
          and pd.Timestamp(tx_max) >= pd.Timestamp(END) - pd.Timedelta(days=3), [str(tx_min), str(tx_max)])

    months_present = {p.name.removeprefix("ym=") for p in (cfg.proc / "user_daily").glob("ym=*") if p.is_dir()}
    missing_months = [m for m in MONTHS if m not in months_present]
    check("логи есть за каждый месяц окна", not missing_months, missing_months or "все 27 месяцев")

    lab = con.execute("""SELECT label_month, COUNT(*) AS n, COUNT(DISTINCT uid) AS users,
                                AVG(is_churn) AS churn, COUNT(*) FILTER (WHERE is_churn NOT IN (0, 1)) AS bad
                         FROM labels GROUP BY 1 ORDER BY 1""").df()
    for month, spec in LABEL_SETS.items():
        row = lab[lab["label_month"] == month]
        check(f"метки {month} ({spec['role']}) есть", not row.empty and int(row["n"].iloc[0]) > 0,
              int(row["n"].iloc[0]) if not row.empty else 0)
        if row.empty:
            continue
        r = row.iloc[0]
        check(f"метки {month}: один uid — одна метка", int(r["n"]) == int(r["users"]), int(r["n"] - r["users"]))
        check(f"метки {month}: is_churn ∈ {{0, 1}}", int(r["bad"]) == 0, int(r["bad"]))
        check(f"метки {month}: доля оттока правдоподобна (0,5–50 %)", 0.005 <= float(r["churn"]) <= 0.5,
              float(r["churn"]), severity="warning")
        snap = spec["snapshot"]
        cover = one(f"""SELECT AVG(CAST(uid IN (SELECT uid FROM transactions_raw WHERE transaction_date < DATE '{snap}') AS DOUBLE))
                        FROM labels WHERE label_month = '{month}'""")
        check(f"метки {month}: у пользователей есть история транзакций до среза {snap}", cover >= 0.5, float(cover),
              severity="warning", note="без истории признаки транзакций пустые")

    if len(LABEL_SETS) == 2:
        months = list(LABEL_SETS)
        overlap = one(f"""SELECT COUNT(*) FROM labels a JOIN labels b USING (uid)
                          WHERE a.label_month = '{months[0]}' AND b.label_month = '{months[1]}'""")
        check("пересечение пользователей обучения и отложенной выборки (справочно)", True, overlap, severity="info",
              note="одни и те же подписчики в разные месяцы: проверка «вне времени», а не «вне пользователей»")

    con.close()
    errors = [c for c in checks if not c["ok"] and c["severity"] == "error"]
    warnings = [c for c in checks if not c["ok"] and c["severity"] == "warning"]
    write_json(out_dir / "validation.json", {"checks": checks, "labels": lab.to_dict("records")})
    for c in checks:
        mark = "OK " if c["ok"] else ("ERR" if c["severity"] == "error" else "WARN")
        log(f"validate: [{mark}] {c['check']}: {c['value']}")
    if errors:
        raise ValidationError("Проверки данных не пройдены: " + "; ".join(c["check"] for c in errors))
    return {"n_checks": len(checks), "errors": len(errors), "warnings": len(warnings),
            "outputs": [out_dir / "validation.json"]}
