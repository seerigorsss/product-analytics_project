"""Общие функции этапов: подключение DuckDB, журнал, JSON, форматирование чисел."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from .config import Settings


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def connect(cfg: Settings) -> duckdb.DuckDBPyConnection:
    """База DuckDB в памяти: этапы читают и пишут Parquet, файл work.duckdb ноутбука PA-S1 не трогается."""
    cfg.tmp.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"SET memory_limit = '{cfg.memory_limit}'")
    con.execute(f"SET threads = {cfg.threads}")
    con.execute(f"SET temp_directory = '{cfg.tmp.as_posix()}'")
    con.execute("SET preserve_insertion_order = false")
    return con


def to_jsonable(o):
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return None if math.isnan(f) or math.isinf(f) else f
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (pd.Timestamp, np.datetime64)):
        return str(pd.Timestamp(o).date()) if pd.Timestamp(o) == pd.Timestamp(o).normalize() else str(o)
    if isinstance(o, Path):
        return o.as_posix()
    if isinstance(o, np.ndarray):
        return to_jsonable(o.tolist())
    return o


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(to_jsonable(obj), ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_parquet(df: pd.DataFrame, path: Path) -> None:
    """pandas → Parquet через DuckDB (pyarrow в окружении проекта не нужен)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.parquet")
    con = duckdb.connect()
    con.register("frame", df)
    con.execute(f"COPY frame TO '{tmp.as_posix()}' (FORMAT parquet, COMPRESSION zstd)")
    con.close()
    tmp.replace(path)


def read_parquet(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    cols = ", ".join(f'"{c}"' for c in columns) if columns else "*"
    con = duckdb.connect()
    df = con.execute(f"SELECT {cols} FROM read_parquet('{Path(path).as_posix()}')").df()
    con.close()
    return df


def num(x) -> str:
    return "—" if x is None or pd.isna(x) else f"{float(x):,.0f}".replace(",", " ")


def pct(x, digits: int = 1) -> str:
    return "—" if x is None or pd.isna(x) else f"{100 * float(x):.{digits}f}%".replace(".", ",")


def dec(x, digits: int = 3) -> str:
    return "—" if x is None or pd.isna(x) else f"{float(x):.{digits}f}".replace(".", ",")


def money(x) -> str:
    return "—" if x is None or pd.isna(x) else f"{float(x):,.0f}".replace(",", " ") + " ден. ед."
