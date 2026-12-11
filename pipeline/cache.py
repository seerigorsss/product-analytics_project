"""Запуск этапов с кэшем промежуточных результатов.

Отпечаток этапа = хеш (код модуля этапа + общий код + параметры этапа + отпечатки входных этапов).
Если отпечаток совпадает с сохранённым в data/processed/<режим>/s3/<этап>/_stage.json и все выходные файлы
на месте, этап пропускается. Изменили код, параметр или пересчитали входной этап — пересчитываются этот этап
и все, кто от него зависит.

Этап extract особый: он всегда проверяет рабочий слой Parquet (сборка идемпотентна, как в PA-S1, — готовые
файлы не пересобираются), а его отпечаток строится по размерам и датам изменения файлов слоя.
"""
from __future__ import annotations

import hashlib
import importlib
import inspect
import json
import time
import traceback
from dataclasses import asdict, is_dataclass
from pathlib import Path

from . import STAGES
from .common import log, read_json, to_jsonable, write_json
from .config import Settings, settings

DEPS = {
    "extract": [],
    "validate": ["extract"],
    "transform": ["validate"],
    "model": ["transform"],
    "forecast": ["transform"],
    "report": ["model", "forecast"],
}
SHARED_MODULES = ["config", "common", "cache"]
EXTRA_MODULES = {"report": ["plots"]}   # модули, от кода которых зависит этап помимо своего


def _source_hash(module_names: list[str]) -> str:
    h = hashlib.sha256()
    for name in module_names:
        h.update(inspect.getsource(importlib.import_module(f"pipeline.{name}")).encode("utf-8"))
    return h.hexdigest()


def _fingerprint(stage: str, params: dict, dep_prints: dict) -> str:
    payload = {"stage": stage, "code": _source_hash([stage, *EXTRA_MODULES.get(stage, []), *SHARED_MODULES]),
               "params": to_jsonable(params),
               "deps": dep_prints}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


def stage_dir(cfg: Settings, stage: str) -> Path:
    return cfg.s3 / stage


def load_meta(cfg: Settings, stage: str) -> dict | None:
    path = stage_dir(cfg, stage) / "_stage.json"
    return read_json(path) if path.is_file() else None


def _outputs_exist(cfg: Settings, meta: dict) -> bool:
    return all((cfg.root / p).exists() for p in meta.get("outputs", []))


def _expand(stages, force) -> tuple[list[str], set[str]]:
    wanted = list(STAGES) if not stages else [s for s in STAGES if s in set(stages)]
    unknown = (set(stages or []) | set(force)) - set(STAGES) - {"all"}
    if unknown:
        raise ValueError(f"Неизвестные этапы: {sorted(unknown)}. Есть: {STAGES}")
    # чтобы выполнить этап, нужны все его входы
    need = set(wanted)
    changed = True
    while changed:
        changed = False
        for s in list(need):
            for d in DEPS[s]:
                if d not in need:
                    need.add(d)
                    changed = True
    forced = set(STAGES) if "all" in force else set(force)
    # принудительный пересчёт тянет за собой всех потомков
    changed = True
    while changed:
        changed = False
        for s, deps in DEPS.items():
            if s not in forced and forced & set(deps):
                forced.add(s)
                changed = True
    return [s for s in STAGES if s in need], forced


def run_pipeline(stages=None, force=(), notebook: bool = False) -> dict:
    cfg = settings()
    cfg.s3.mkdir(parents=True, exist_ok=True)
    order, forced = _expand(stages, force)
    log(f"Пайплайн PA-S3 · данные {cfg.data_mode} · выборка {cfg.sample_pct}% · этапы: {' → '.join(order)}")
    done: dict[str, dict] = {}
    t_all = time.time()
    for stage in order:
        module = importlib.import_module(f"pipeline.{stage}")
        params = module.params(cfg) if hasattr(module, "params") else {}
        if is_dataclass(params):
            params = asdict(params)
        dep_prints = {d: done[d]["fingerprint"] for d in DEPS[stage]}
        out_dir = stage_dir(cfg, stage)
        out_dir.mkdir(parents=True, exist_ok=True)
        old = load_meta(cfg, stage)

        if stage == "extract":
            t0 = time.time()
            result = module.run(cfg, out_dir)
            fp = _fingerprint(stage, {**params, "layer": result.pop("layer_stats")}, dep_prints)
            meta = {"stage": stage, "fingerprint": fp, "outputs": result.pop("outputs", []), "summary": result,
                    "seconds": round(time.time() - t0, 1), "cached": not result.get("built_any", False),
                    "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
            write_json(out_dir / "_stage.json", meta)
            done[stage] = meta
            log(f"extract: рабочий слой {'собран' if result.get('built_any') else 'уже готов'} · {meta['seconds']} с")
            continue

        fp = _fingerprint(stage, params, dep_prints)
        if stage not in forced and old and old.get("fingerprint") == fp and _outputs_exist(cfg, old):
            old["cached"] = True
            done[stage] = old
            log(f"{stage}: из кэша (отпечаток {fp})")
            continue

        log(f"{stage}: выполняется…")
        t0 = time.time()
        try:
            result = module.run(cfg, out_dir) or {}
        except Exception:
            log(f"{stage}: ОШИБКА\n{traceback.format_exc()}")
            raise
        outputs = [Path(p).resolve().relative_to(cfg.root).as_posix() for p in result.pop("outputs", [])]
        meta = {"stage": stage, "fingerprint": fp, "outputs": outputs, "summary": result,
                "seconds": round(time.time() - t0, 1), "cached": False,
                "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
        write_json(out_dir / "_stage.json", meta)
        done[stage] = meta
        log(f"{stage}: готово · {meta['seconds']} с")

    log(f"Пайплайн завершён за {time.time() - t_all:,.1f} с")
    if notebook:
        from .report import execute_notebook  # noqa: PLC0415

        execute_notebook(cfg)
    return done
