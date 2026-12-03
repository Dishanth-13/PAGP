"""Workload 6 experiment driver entry point (see engine/popeval_experiments.py).

    python scripts/popeval_experiments.py --smoke
    python scripts/popeval_experiments.py --group E3c E4 --dry-run
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from engine.popeval_experiments import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
