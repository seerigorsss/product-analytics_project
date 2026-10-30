#!/usr/bin/env python3
"""Загрузка и распаковка данных «WSDM — KKBox's Churn Prediction Challenge» в data/raw/.

    python scripts/download_data.py                  # скачать через Kaggle API и распаковать
    python scripts/download_data.py --extract-only   # архивы уже лежат в data/raw (скачаны в браузере)
    python scripts/download_data.py --keep-archives  # не удалять .zip/.7z после распаковки

Перед первым запуском:
  1. Создайте API-токен Kaggle (профиль → Settings → API → Generate New Token) и сохраните его
     в файл ~/.kaggle/access_token или в переменную окружения KAGGLE_API_TOKEN (README, шаг 5).
     В код токен не вставляется.
  2. Примите правила соревнования на странице
     https://www.kaggle.com/competitions/kkbox-churn-prediction-challenge/rules
     без этого API вернёт 403.

Архивы соревнования упакованы в 7z. Для распаковки нужен 7-Zip (команда 7z / 7zz / 7za)
или Python-пакет py7zr (pip install py7zr) — 7-Zip заметно быстрее на user_logs.csv (~30 ГБ).
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

COMPETITION = "kkbox-churn-prediction-challenge"
RULES_URL = f"https://www.kaggle.com/competitions/{COMPETITION}/rules"
REQUIRED = ["members_v3.csv", "transactions.csv", "transactions_v2.csv",
            "user_logs.csv", "user_logs_v2.csv", "train.csv", "train_v2.csv"]
SEVEN_ZIP = ["7z", "7zz", "7za", r"C:\Program Files\7-Zip\7z.exe", r"C:\Program Files (x86)\7-Zip\7z.exe"]
MIN_FREE_GB = 50
ROOT = Path(__file__).resolve().parent.parent  # корень репозитория — независимо от того, откуда запущен скрипт


def find_7z() -> str | None:
    for cand in SEVEN_ZIP:
        found = shutil.which(cand) or (cand if Path(cand).is_file() else None)
        if found:
            return found
    return None


def missing(raw: Path) -> list[str]:
    return [name for name in REQUIRED if not (raw / name).is_file()]


def download(raw: Path) -> None:
    kaggle = shutil.which("kaggle")
    if kaggle is None:
        sys.exit("Не найден kaggle CLI. Активируйте виртуальное окружение и выполните: pip install -r requirements.txt")
    print("Скачиваю архив соревнования (несколько ГБ, займёт время)…", flush=True)
    result = subprocess.run([kaggle, "competitions", "download", "-c", COMPETITION, "-p", str(raw)])
    if result.returncode != 0:
        sys.exit("Kaggle вернул ошибку. Частые причины:\n"
                 "  • 401 — не найден API-токен: файл ~/.kaggle/access_token или переменная KAGGLE_API_TOKEN (README, шаг 5);\n"
                 f"  • не приняты правила соревнования — откройте {RULES_URL} и примите их.\n"
                 "Можно скачать архив вручную (кнопка Download All на вкладке Data), положить в data/raw "
                 "и запустить: python scripts/download_data.py --extract-only")


def extract_7z(archive: Path, dest: Path) -> None:
    exe = find_7z()
    if exe:
        result = subprocess.run([exe, "x", "-y", f"-o{dest}", str(archive)], stdout=subprocess.DEVNULL)
        if result.returncode != 0:
            raise RuntimeError(f"7-Zip не смог распаковать {archive.name}")
        return
    try:
        import py7zr  # noqa: PLC0415
    except ImportError:
        sys.exit("Для .7z нужен 7-Zip (7z в PATH) или пакет py7zr: pip install py7zr")
    with py7zr.SevenZipFile(archive, mode="r") as z:
        z.extractall(path=dest)


def extract_all(raw: Path, keep: bool) -> None:
    work = raw / "_extract"
    work.mkdir(exist_ok=True)
    already_unpacked = any(work.rglob("*.7z")) or any(work.rglob("*.csv"))
    for archive in sorted(raw.glob("*.zip")):
        if already_unpacked:
            break  # zip уже распакован в прошлый раз — не тратим время повторно
        print(f"zip  → {archive.name}", flush=True)
        with zipfile.ZipFile(archive) as z:
            z.extractall(work)
    # .7z могут лежать и в data/raw (скачаны по одному), и внутри распакованного zip
    for archive in sorted({*raw.glob("*.7z"), *work.rglob("*.7z")}):
        name = archive.name.removesuffix(".7z")
        if name not in REQUIRED or (raw / name).is_file():
            continue  # sample_submission и прочее не нужно; уже распакованное не трогаем
        print(f"7z   → {archive.name}", flush=True)
        extract_7z(archive, work)
    # некоторые архивы распаковываются во вложенные папки — собираем нужные CSV в data/raw/
    for name in REQUIRED:
        target = raw / name
        if target.is_file():
            continue
        hits = sorted(work.rglob(name))
        if hits:
            shutil.move(str(hits[0]), target)
    # архивы удаляем только когда все CSV на месте: прерванная распаковка не заставит качать заново
    if not missing(raw):
        shutil.rmtree(work, ignore_errors=True)
        if not keep:
            for archive in [*raw.glob("*.zip"), *raw.glob("*.7z")]:
                archive.unlink()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default=str(ROOT / "data" / "raw"), help="куда положить CSV (по умолчанию data/raw проекта)")
    ap.add_argument("--extract-only", action="store_true", help="не скачивать, только распаковать архивы в --raw")
    ap.add_argument("--keep-archives", action="store_true", help="не удалять архивы после распаковки")
    args = ap.parse_args()

    raw = Path(args.raw)
    raw.mkdir(parents=True, exist_ok=True)
    print(f"Папка данных: {raw.resolve()}", flush=True)
    free_gb = shutil.disk_usage(raw).free / 1e9
    if free_gb < MIN_FREE_GB:
        print(f"⚠️  Свободно {free_gb:.0f} ГБ, рекомендуется ≥ {MIN_FREE_GB} ГБ "
              "(архивы + CSV ≈ 30+ ГБ + рабочий слой Parquet).", flush=True)

    if not missing(raw):
        print("Все CSV уже на месте.")
    else:
        has_archives = any(raw.rglob("*.zip")) or any(raw.rglob("*.7z"))  # в т.ч. в _extract
        if not args.extract_only and not has_archives:
            download(raw)
        extract_all(raw, keep=args.keep_archives)

    lost = missing(raw)
    for name in REQUIRED:
        path = raw / name
        size = f"{path.stat().st_size / 1e9:6.2f} ГБ" if path.is_file() else "   —   "
        print(f"  {size}  {name}")
    if lost:
        sys.exit(f"Не хватает файлов: {', '.join(lost)}. Проверьте архив соревнования.")
    print("Готово. Дальше: откройте pa_s1_kkbox.ipynb и выполните Run All (см. README).")


if __name__ == "__main__":
    main()
