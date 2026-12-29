"""Benchmark campaign for workloads 1-5 used in the paper.

Calls only the public engine API (engine.runner) and stores every summary row
as JSON, together with the environment, so each number in the paper can be
traced back to a record. Run from the repository root:

    python paper/scripts/run_benchmarks.py --out paper/data/w1to5.json
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from engine.native import Distribution, SortDistribution, load  # noqa: E402
from engine.runner import (run_histogram_experiment, run_matmul_experiment,  # noqa: E402
                           run_monte_carlo_experiment, run_reduction_experiment,
                           run_sorting_experiment)

THREADS = 16


def _record(workload: str, params: dict, exp) -> dict:
    return {"workload": workload, "params": params, "timestamp": time.time(),
            "rows": exp.summary_rows()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "paper" / "data" / "w1to5.json"))
    args = ap.parse_args()
    eng = load()
    probe = eng.cuda_probe()
    if not probe.available:
        sys.exit(f"CUDA unavailable: {probe.message}")
    recs: list[dict] = []

    def run(workload, params, fn):
        t0 = time.time()
        recs.append(_record(workload, params, fn()))
        print(f"{workload:12s} {params}  {time.time() - t0:5.1f} s", flush=True)

    for n in (512, 1024, 2048):
        run("matmul", {"n": n, "reps": 5},
            lambda n=n: run_matmul_experiment(n, n, n, threads=THREADS, repetitions=5, engine=eng))
    for n in (10**5, 10**6, 10**7):
        run("reduction", {"n": n, "input": "random", "reps": 10},
            lambda n=n: run_reduction_experiment(n, threads=THREADS, repetitions=10, engine=eng))
    for d in Distribution:
        run("histogram", {"n": 10**7, "bins": 256, "distribution": d.name.lower(), "reps": 10},
            lambda d=d: run_histogram_experiment(10**7, 256, distribution=d, threads=THREADS,
                                                 repetitions=10, engine=eng))
    for n in (10**5, 10**6):
        run("histogram", {"n": n, "bins": 256, "distribution": "uniform", "reps": 10},
            lambda n=n: run_histogram_experiment(n, 256, threads=THREADS, repetitions=10, engine=eng))
    for n in (10**4, 10**5, 10**6, 10**7):
        run("sorting", {"n": n, "distribution": "uniform", "reps": 5},
            lambda n=n: run_sorting_experiment(n, threads=THREADS, repetitions=5, engine=eng))
    run("sorting", {"n": 10**7, "distribution": "sorted", "reps": 5},
        lambda: run_sorting_experiment(10**7, distribution=SortDistribution.SORTED, threads=THREADS,
                                       repetitions=5, engine=eng))
    for n in (10**5, 10**6, 10**7, 10**8):
        run("monte_carlo", {"samples": n, "seed": 20251201, "reps": 10},
            lambda n=n: run_monte_carlo_experiment(n, seed=20251201, threads=THREADS, repetitions=10,
                                                   engine=eng))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    env = {"python": platform.python_version(), "platform": platform.platform(),
           "cuda_probe": probe.message, "threads_requested": THREADS}
    try:
        env["build"] = eng.build_info()
    except Exception as exc:  # build info is optional metadata
        env["build"] = repr(exc)
    out.write_text(json.dumps({"environment": env, "records": recs}, indent=1, default=str),
                   encoding="utf-8")
    print("wrote", out, len(recs), "experiments")


if __name__ == "__main__":
    main()
