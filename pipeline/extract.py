"""Этап extract: исходные CSV → рабочий слой Parquet data/processed/<режим>/.

Код сборки слоя перенесён из ноутбука PA-S1 (§0) без изменений: те же типы столбцов, uid = hash(msno),
даты YYYYMMDD → DATE, логи по месяцам и таблица «пользователь × день». Если ноутбук PA-S1 уже собрал слой,
этап его переиспользует и CSV не читает (их можно удалить после сборки, как советует README).

Если CSV нет: в режиме fake демо-данные генерируются скриптом scripts/make_fake_data.py, в режиме kkbox данные
скачиваются scripts/download_data.py при наличии токена Kaggle; иначе — понятная ошибка с инструкцией.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from .common import connect, log
from .config import SECS_PER_DAY, Settings

RAW_FILES = {   # таблица: [(файл, метка источника)]
    "members":      [("members_v3.csv", None)],
    "transactions": [("transactions.csv", "v1"), ("transactions_v2.csv", "v2")],
    "user_logs":    [("user_logs.csv", "v1"), ("user_logs_v2.csv", "v2")],
    "labels":       [("train.csv", "2017-02"), ("train_v2.csv", "2017-03")],
}
COLUMNS = {     # явные типы: не полагаемся на автоопределение на 30 ГБ
    "members": {"msno": "VARCHAR", "city": "INTEGER", "bd": "INTEGER", "gender": "VARCHAR",
                "registered_via": "INTEGER", "registration_init_time": "BIGINT"},
    "transactions": {"msno": "VARCHAR", "payment_method_id": "INTEGER", "payment_plan_days": "INTEGER",
                     "plan_list_price": "DOUBLE", "actual_amount_paid": "DOUBLE", "is_auto_renew": "INTEGER",
                     "transaction_date": "BIGINT", "membership_expire_date": "BIGINT", "is_cancel": "INTEGER"},
    "user_logs": {"msno": "VARCHAR", "date": "BIGINT", "num_25": "BIGINT", "num_50": "BIGINT", "num_75": "BIGINT",
                  "num_985": "BIGINT", "num_100": "BIGINT", "num_unq": "BIGINT", "total_secs": "DOUBLE"},
    "labels": {"msno": "VARCHAR", "is_churn": "INTEGER"},
}
REQUIRED_CSV = [name for files in RAW_FILES.values() for name, _ in files]
LAYER_FILES = ["members.parquet", "transactions.parquet", "labels.parquet"]
LAYER_DIRS = ["user_logs", "user_daily"]


def params(cfg: Settings) -> dict:
    return {"data_mode": cfg.data_mode, "sample_pct": cfg.sample_pct}


def layer_ready(cfg: Settings) -> bool:
    return (all((cfg.proc / f).is_file() for f in LAYER_FILES)
            and all((cfg.proc / d / "_SUCCESS").is_file() for d in LAYER_DIRS))


def layer_stats(cfg: Settings) -> dict:
    """Размеры и даты изменения файлов слоя — по ним строится отпечаток этапа."""
    stats = {}
    for f in LAYER_FILES:
        st = (cfg.proc / f).stat()
        stats[f] = [st.st_size, int(st.st_mtime)]
    for d in LAYER_DIRS:
        files = sorted((cfg.proc / d).rglob("*.parquet"))
        stats[d] = [len(files), sum(p.stat().st_size for p in files), int((cfg.proc / d / "_SUCCESS").stat().st_mtime)]
    return stats


def kaggle_token_available() -> bool:
    home = Path.home() / ".kaggle"
    return bool(os.getenv("KAGGLE_API_TOKEN") or (os.getenv("KAGGLE_USERNAME") and os.getenv("KAGGLE_KEY"))
                or (home / "access_token").is_file() or (home / "kaggle.json").is_file())


def ensure_raw(cfg: Settings) -> None:
    missing = [n for n in REQUIRED_CSV if not sorted(cfg.raw.rglob(n))]
    if not missing:
        return
    if cfg.data_mode == "fake":
        log(f"extract: нет демо-данных в {cfg.raw} — генерирую ({cfg.fake_users} пользователей)")
        subprocess.run([sys.executable, str(cfg.root / "scripts" / "make_fake_data.py"),
                        "--users", str(cfg.fake_users), "--out", str(cfg.raw)], check=True)
        return
    if kaggle_token_available():
        log("extract: CSV KKBox не найдены — скачиваю с Kaggle (scripts/download_data.py)")
        subprocess.run([sys.executable, str(cfg.root / "scripts" / "download_data.py")], check=True)
        if not [n for n in REQUIRED_CSV if not sorted(cfg.raw.rglob(n))]:
            return
    raise FileNotFoundError(
        f"Нет рабочего слоя {cfg.proc} и исходных CSV в {cfg.raw}: не хватает {missing}.\n"
        "Что сделать: положите данные соревнования в data/raw (README, шаги 5–6: python scripts/download_data.py) "
        "или передайте токен Kaggle (переменная KAGGLE_API_TOKEN) — тогда этап скачает их сам.\n"
        "Для проверки окружения без настоящих данных: KKBOX_DATA=fake.")


class LayerBuilder:
    """Сборка слоя — перенос функций build_* из ноутбука PA-S1 (§0)."""

    def __init__(self, cfg: Settings):
        self.cfg = cfg
        self.con = connect(cfg)
        self.sample_filter = f"hash(msno) % 100 < {cfg.sample_pct}"
        self.meta_path = cfg.proc / "build_meta.json"

    def raw_file(self, name: str) -> Path:
        hits = sorted(self.cfg.raw.rglob(name))
        if not hits:
            raise FileNotFoundError(f"Нет файла {name} в {self.cfg.raw.resolve()}")
        return hits[0]

    def read_csv_sql(self, table: str, file_name: str) -> str:
        types = ", ".join(f"'{col}': '{typ}'" for col, typ in COLUMNS[table].items())
        return f"read_csv('{self.raw_file(file_name).as_posix()}', header = true, types = {{{types}}})"

    @staticmethod
    def as_date(col: str) -> str:
        return f"CAST(try_strptime(CAST({col} AS VARCHAR), '%Y%m%d') AS DATE)"

    def union_sources(self, table: str, select: str) -> str:
        return "\nUNION ALL\n".join(
            select.format(csv=self.read_csv_sql(table, name), src=f"'{tag}'" if tag else "NULL")
            for name, tag in RAW_FILES[table])

    def update_meta(self, **values) -> None:
        meta = json.loads(self.meta_path.read_text(encoding="utf-8")) if self.meta_path.exists() else {}
        meta.update(values)
        self.meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    def write_parquet(self, make_sql, out: Path) -> bool:
        if out.exists():
            return False
        tmp = out.with_name(out.stem + ".tmp.parquet")
        self.con.execute(f"COPY ({make_sql()}) TO '{tmp.as_posix()}' (FORMAT parquet, COMPRESSION zstd)")
        os.replace(tmp, out)
        return True

    def build_members(self) -> bool:
        built = self.write_parquet(lambda: self.union_sources("members", f"""
            SELECT hash(msno) AS uid, city, bd, gender, registered_via,
                   {self.as_date('registration_init_time')} AS registration_date
            FROM {{csv}} WHERE {self.sample_filter}"""), self.cfg.proc / "members.parquet")
        meta = json.loads(self.meta_path.read_text(encoding="utf-8")) if self.meta_path.exists() else {}
        if built or "msno_distinct" not in meta:
            rows, msno_n, uid_n = self.con.execute(
                f"SELECT COUNT(*), COUNT(DISTINCT msno), COUNT(DISTINCT hash(msno)) "
                f"FROM {self.read_csv_sql('members', 'members_v3.csv')}").fetchone()
            self.update_meta(members_rows=rows, msno_distinct=msno_n, uid_distinct=uid_n)
        return built

    def build_transactions(self) -> bool:
        return self.write_parquet(lambda: self.union_sources("transactions", f"""
            SELECT hash(msno) AS uid, payment_method_id, payment_plan_days, plan_list_price, actual_amount_paid,
                   is_auto_renew, {self.as_date('transaction_date')} AS transaction_date,
                   {self.as_date('membership_expire_date')} AS expire_date, is_cancel, {{src}} AS src
            FROM {{csv}} WHERE {self.sample_filter}"""), self.cfg.proc / "transactions.parquet")

    def build_labels(self) -> bool:
        return self.write_parquet(lambda: self.union_sources("labels", f"""
            SELECT hash(msno) AS uid, is_churn, {{src}} AS label_month
            FROM {{csv}} WHERE {self.sample_filter}"""), self.cfg.proc / "labels.parquet")

    def build_user_logs(self) -> bool:
        out = self.cfg.proc / "user_logs"
        if (out / "_SUCCESS").exists():
            return False
        shutil.rmtree(out, ignore_errors=True)
        select = self.union_sources("user_logs", f"""
            SELECT uid, log_date, num_25, num_50, num_75, num_985, num_100, num_unq, total_secs,
                   COALESCE(strftime(log_date, '%Y-%m'), 'invalid') AS ym
            FROM (SELECT hash(msno) AS uid, {self.as_date('"date"')} AS log_date,
                         num_25, num_50, num_75, num_985, num_100, num_unq, total_secs
                  FROM {{csv}} WHERE {self.sample_filter})""")
        self.con.execute(f"COPY ({select}) TO '{out.as_posix()}' (FORMAT parquet, COMPRESSION zstd, PARTITION_BY (ym))")
        out.mkdir(parents=True, exist_ok=True)
        (out / "_SUCCESS").touch()
        return True

    def build_user_daily(self) -> bool:
        out = self.cfg.proc / "user_daily"
        if (out / "_SUCCESS").exists():
            return False
        shutil.rmtree(out, ignore_errors=True)
        raw_rows = distinct_rows = distinct_valid = 0
        for part in sorted(p for p in (self.cfg.proc / "user_logs").glob("ym=*") if p.is_dir()):
            src = f"read_parquet('{part.as_posix()}/*.parquet', hive_partitioning = false)"
            r, d, v = self.con.execute(f"""
                SELECT (SELECT COUNT(*) FROM {src}),
                       (SELECT COUNT(*) FROM (SELECT DISTINCT * FROM {src})),
                       (SELECT COUNT(*) FROM (SELECT DISTINCT * FROM {src}) WHERE log_date IS NOT NULL)""").fetchone()
            raw_rows, distinct_rows, distinct_valid = raw_rows + r, distinct_rows + d, distinct_valid + v
            dst = out / part.name
            dst.mkdir(parents=True, exist_ok=True)
            self.con.execute(f"""
                COPY (
                    SELECT uid, log_date,
                           COUNT(*)                        AS n_rows,
                           CAST(SUM(num_25)  AS BIGINT)    AS num_25,
                           CAST(SUM(num_50)  AS BIGINT)    AS num_50,
                           CAST(SUM(num_75)  AS BIGINT)    AS num_75,
                           CAST(SUM(num_985) AS BIGINT)    AS num_985,
                           CAST(SUM(num_100) AS BIGINT)    AS num_100,
                           CAST(SUM(num_unq) AS BIGINT)    AS num_unq,
                           SUM(CASE WHEN total_secs BETWEEN 0 AND {SECS_PER_DAY} THEN total_secs END) AS total_secs,
                           COUNT(*) FILTER (WHERE total_secs < 0 OR total_secs > {SECS_PER_DAY}) AS n_bad_secs
                    FROM (SELECT DISTINCT * FROM {src})
                    WHERE log_date IS NOT NULL
                    GROUP BY uid, log_date
                ) TO '{(dst / "data.parquet").as_posix()}' (FORMAT parquet, COMPRESSION zstd)""")
        self.update_meta(logs_raw_rows=raw_rows, logs_distinct_rows=distinct_rows, logs_distinct_valid_rows=distinct_valid)
        out.mkdir(parents=True, exist_ok=True)
        (out / "_SUCCESS").touch()
        return True


def run(cfg: Settings, out_dir: Path) -> dict:
    cfg.proc.mkdir(parents=True, exist_ok=True)
    built = {}
    if not layer_ready(cfg):
        ensure_raw(cfg)
        builder = LayerBuilder(cfg)
        for name, step in [("members", builder.build_members), ("transactions", builder.build_transactions),
                           ("labels", builder.build_labels), ("user_logs", builder.build_user_logs),
                           ("user_daily", builder.build_user_daily)]:
            built[name] = step()
            log(f"extract: {name:<13} {'собрано' if built[name] else 'уже готово'}")
        builder.con.close()
    outputs = [(cfg.proc / f).relative_to(cfg.root).as_posix() for f in LAYER_FILES]
    outputs += [(cfg.proc / d / "_SUCCESS").relative_to(cfg.root).as_posix() for d in LAYER_DIRS]
    return {"built": built, "built_any": any(built.values()), "layer": cfg.proc.relative_to(cfg.root).as_posix(),
            "layer_stats": layer_stats(cfg), "outputs": outputs}
