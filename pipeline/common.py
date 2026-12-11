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


def system_memory_bytes() -> int | None:
    """Сколько памяти реально доступно процессу: лимит контейнера (cgroup), иначе вся память машины / VM WSL2."""
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            value = Path(path).read_text().strip()
            if value.isdigit() and int(value) < 1 << 50:   # «max» или огромное число — лимита нет
                return int(value)
        except OSError:
            pass
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    try:
        import psutil  # noqa: PLC0415 — есть в окружении Jupyter; на Windows /proc нет

        return int(psutil.virtual_memory().total)
    except Exception:  # noqa: BLE001
        return None


def parse_size(text: str) -> float | None:
    """'10GB' / '6GiB' / '512MB' → байты."""
    t = text.strip().upper().replace("IB", "B")
    for unit, mult in (("TB", 1e12), ("GB", 1e9), ("MB", 1e6), ("KB", 1e3), ("B", 1)):
        if t.endswith(unit):
            try:
                return float(t[: -len(unit)]) * mult
            except ValueError:
                return None
    return None


_MEMORY_NOTE_SHOWN = False


def effective_memory_limit(cfg: Settings) -> str:
    """KKBOX_MEMORY_LIMIT, но не больше 65 % доступной памяти. В Docker Desktop контейнер видит память VM WSL2,
    которая обычно меньше памяти компьютера: лимит из .env (например, 10GB) там приводит к «Cannot allocate memory»."""
    global _MEMORY_NOTE_SHOWN
    asked, total = parse_size(cfg.memory_limit), system_memory_bytes()
    if not asked or not total or asked <= 0.65 * total:
        return cfg.memory_limit
    capped = f"{0.65 * total / 1e9:.1f}GB"
    if not _MEMORY_NOTE_SHOWN:
        log(f"лимит памяти DuckDB снижен: KKBOX_MEMORY_LIMIT={cfg.memory_limit}, а доступно {total / 1e9:.1f} ГБ → {capped}")
        _MEMORY_NOTE_SHOWN = True
    return capped


def connect(cfg: Settings) -> duckdb.DuckDBPyConnection:
    """База DuckDB в памяти: этапы читают и пишут Parquet, файл work.duckdb ноутбука PA-S1 не трогается.
    Промежуточные данные, не влезающие в лимит, DuckDB выгружает во временную папку cfg.tmp."""
    cfg.tmp.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"SET memory_limit = '{effective_memory_limit(cfg)}'")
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
