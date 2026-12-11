"""CLI пайплайна: python -m pipeline [--stages …] [--force …] [--notebook]."""
from __future__ import annotations

import argparse
import sys

from . import STAGES, run


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m pipeline",
        description="PA-S3: extract → validate → transform → model → forecast → report, с кэшем этапов. "
                    "Режим данных — переменные KKBOX_* или файл .env (как в ноутбуках).")
    ap.add_argument("--stages", nargs="+", choices=STAGES, help="выполнить только эти этапы (и нужные им входы)")
    ap.add_argument("--force", nargs="+", default=[], choices=[*STAGES, "all"],
                    help="пересчитать этапы, даже если они есть в кэше (вместе с зависимыми)")
    ap.add_argument("--notebook", action="store_true",
                    help="после пайплайна выполнить pa_s3_churn_forecast.ipynb и сохранить его с выводами")
    args = ap.parse_args(argv)
    run(stages=args.stages, force=args.force, notebook=args.notebook)
    return 0


if __name__ == "__main__":
    sys.exit(main())
