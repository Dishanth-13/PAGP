"""Experiment execution (pure Python, no Streamlit).

A validated workspace configuration expands into a list of *runs* (one per
sweep point x OpenMP thread count). Each run calls the existing
engine.runner experiment function with the selected modes; the result is
stored compactly: metrics.summarize rows plus small workload-specific extras
(never input arrays). CUDA modes are passed through unchanged - when CUDA is
unavailable the runner reports CUDA_UNAVAILABLE, it never substitutes a CPU
run.
"""
from __future__ import annotations

import itertools
import math
import time
import traceback
from dataclasses import dataclass
from datetime import datetime
from typing import Callable, Optional

from engine import runner
from engine.native import (HIST_DEFAULT_RANGE, Distribution, HistMode, McMode, Mode, NativeEngine,
                           PopEvalMode, ReduceMode, SortDistribution, SortMode)

from .workload_config import WORKLOADS, validate_config

ProgressFn = Callable[[int, int, str], None]   # (done, total, message)

_MODE_ENUMS = {
    "matmul": Mode,
    "reduction": ReduceMode,
    "histogram": HistMode,
    "sorting": SortMode,
    "monte_carlo": McMode,
    "popeval": PopEvalMode,
}


@dataclass
class RunPlan:
    params: dict      # workload parameters of this run (JSON-friendly)
    threads: int      # OpenMP thread count (0 = OpenMP default)
    label: str        # short human-readable description


def _fmt_n(n: int) -> str:
    if n >= 1_000_000 and n % 1_000_000 == 0:
        return f"{n // 1_000_000:,}M"
    if n >= 1_000 and n % 1_000 == 0:
        return f"{n // 1_000:,}k"
    return f"{n:,}"


def plan_runs(workload: str, cfg: dict) -> list[RunPlan]:
    """Expands a configuration into runs (deterministic order)."""
    use_threads = "openmp" in cfg.get("modes", [])
    thread_list = [int(t) for t in cfg.get("threads") or [0]] if use_threads else [0]
    points: list[tuple[dict, str]] = []
    if workload == "matmul":
        for m, n, k in cfg["dims"]:
            label = f"{m}³" if m == n == k else f"{m}×{k}·{k}×{n}"
            points.append(({"m": int(m), "n": int(n), "k": int(k)}, label))
    elif workload == "reduction":
        for n in cfg["lengths"]:
            points.append(({"n": int(n), "input": cfg.get("input_kind", "random")}, f"n={_fmt_n(int(n))}"))
    elif workload == "histogram":
        for dist, bins, n in itertools.product(cfg["distributions"], cfg["bins"], cfg["lengths"]):
            points.append(({"n": int(n), "bins": int(bins), "distribution": dist},
                           f"{dist}, {int(bins)} bins, n={_fmt_n(int(n))}"))
    elif workload == "sorting":
        for dist, n in itertools.product(cfg["distributions"], cfg["lengths"]):
            points.append(({"n": int(n), "distribution": dist}, f"{dist}, n={_fmt_n(int(n))}"))
    elif workload == "monte_carlo":
        for n in cfg["samples"]:
            points.append(({"samples": int(n), "cuda_block": int(cfg.get("cuda_block", 0)),
                            "cuda_grid": int(cfg.get("cuda_grid", 0))}, f"N={_fmt_n(int(n))}"))
    elif workload == "popeval":
        opts = {k: int(v) for k, v in (cfg.get("options") or {}).items() if v}
        for n, pop in itertools.product(cfg["items"], cfg["populations"]):
            points.append(({"n": int(n), "population": int(pop),
                            "table_kind": cfg.get("table_kind", "realistic"),
                            "population_kind": cfg.get("population_kind", "uniform"), "options": opts},
                           f"N={_fmt_n(int(n))}, P={int(pop)}"))
    else:
        raise ValueError(f"unknown workload {workload!r}")
    plans = []
    for params, label in points:
        for t in thread_list:
            suffix = f", {t} thr" if use_threads and len(thread_list) > 1 else ""
            plans.append(RunPlan(params=params, threads=t, label=label + suffix))
    return plans


def problem_size(workload: str, params: dict) -> float:
    """Single numeric size used for scaling charts and grouping."""
    if workload == "matmul":
        m, n, k = params["m"], params["n"], params["k"]
        return float(m) if m == n == k else round((m * n * k) ** (1 / 3), 1)
    if workload == "monte_carlo":
        return float(params["samples"])
    return float(params["n"])


def _execute(workload: str, plan: RunPlan, cfg: dict, engine: Optional[NativeEngine]):
    """Calls the runner and returns (summary rows, extras)."""
    enum = _MODE_ENUMS[workload]
    by_label = {m.label: m for m in enum}
    modes = [by_label[label] for label in cfg["modes"]]
    common = dict(modes=modes, threads=plan.threads, repetitions=int(cfg["repetitions"]),
                  seed=int(cfg.get("seed", runner.DEFAULT_SEED)), engine=engine)
    if cfg.get("warmup") is not None:
        common.update(cpu_warmup=int(cfg["warmup"]), gpu_warmup=int(cfg["warmup"]))
    p = plan.params
    extra: dict = {}
    if workload == "matmul":
        exp = runner.run_matmul_experiment(p["m"], p["n"], p["k"], **common)
        extra["gflop"] = 2.0 * p["m"] * p["n"] * p["k"] / 1e9
    elif workload == "reduction":
        exp = runner.run_reduction_experiment(p["n"], input_kind=p["input"], **common)
        extra.update(reference_sum=exp.reference_sum, reference_sum_abs=exp.reference_sum_abs)
    elif workload == "histogram":
        exp = runner.run_histogram_experiment(
            p["n"], p["bins"], distribution=Distribution[p["distribution"].upper()],
            value_range=HIST_DEFAULT_RANGE, **common)
        if exp.reference is not None:
            extra["counts"] = [int(c) for c in exp.reference]          # bins <= 65536 integers
            extra["out_of_range"] = int(exp.reference_out_of_range)
            extra["value_range"] = list(HIST_DEFAULT_RANGE)
            extra["max_bin_share"] = (max(extra["counts"]) / p["n"]) if p["n"] else None
    elif workload == "sorting":
        exp = runner.run_sorting_experiment(
            p["n"], distribution=SortDistribution[p["distribution"].upper()], **common)
    elif workload == "popeval":
        exp = runner.run_popeval_experiment(
            p["n"], p["population"], table_kind=p["table_kind"], population_kind=p["population_kind"],
            options=p["options"], **common)
        extra.update(memory=exp.memory, resolved={r.mode.label: r.resolved for r in exp.results},
                     cells=p["n"] * p["population"])
    else:
        exp = runner.run_monte_carlo_experiment(
            p["samples"], cuda_block_size=p["cuda_block"], cuda_grid_size=p["cuda_grid"], **common)
        n = p["samples"]
        pr = math.pi / 4
        extra.update(inside=exp.reference_inside, pi_estimate=exp.pi_estimate,
                     abs_error=abs(exp.pi_estimate - math.pi) if exp.pi_estimate is not None else None,
                     std_error=4.0 * math.sqrt(pr * (1 - pr) / n))
    extra["cuda_available"] = bool(exp.cuda_available)
    extra["cuda_message"] = exp.cuda_message
    rows = exp.summary_rows()
    for row in rows:   # make rows JSON/CSV friendly
        for key, value in list(row.items()):
            if isinstance(value, float) and not math.isfinite(value):
                row[key] = None
    return rows, extra


def run_experiment(workload: str, cfg: dict, *, cuda_available: bool, experiment_id: str,
                   engine: Optional[NativeEngine] = None,
                   progress: Optional[ProgressFn] = None) -> dict:
    """Validates and executes a configuration. Returns a JSON-friendly
    experiment record (see history.py). Raises ValueError on invalid input."""
    check = validate_config(workload, cfg, cuda_available)
    if not check.ok:
        raise ValueError("; ".join(check.errors))
    spec = WORKLOADS[workload]
    plans = plan_runs(workload, cfg)
    started = time.perf_counter()
    runs, errors = [], []
    for i, plan in enumerate(plans):
        if progress:
            progress(i, len(plans), f"Run {i + 1}/{len(plans)}: {plan.label}")
        record = {"label": plan.label, "params": plan.params, "threads": plan.threads,
                  "size": problem_size(workload, plan.params), "rows": [], "extra": {}, "error": None}
        try:
            record["rows"], record["extra"] = _execute(workload, plan, cfg, engine)
        except Exception as exc:   # surfaced to the user, never hidden
            record["error"] = f"{type(exc).__name__}: {exc}"
            errors.append(f"{plan.label}: {record['error']}")
            record["traceback"] = traceback.format_exc(limit=3)
        runs.append(record)
    if progress:
        progress(len(plans), len(plans), "Done")

    # Anything not OK - including a requested CUDA mode that turned out to be
    # unavailable at run time - makes the experiment "partial", never "ok".
    bad_rows = [r for run in runs for r in run["rows"] if r["status"] != "OK"]
    status = "ok"
    if errors or bad_rows:
        status = "failed" if len(errors) == len(runs) else "partial"
    return {
        "id": experiment_id,
        "created": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "workload": workload,
        "workload_title": spec.title,
        "modes": list(cfg["modes"]),
        "threads": sorted({p.threads for p in plans}),
        "repetitions": int(cfg["repetitions"]),
        "warmup": cfg.get("warmup"),
        "seed": int(cfg.get("seed", runner.DEFAULT_SEED)),
        "config": {k: v for k, v in cfg.items() if k not in ("modes",)},
        "cuda_available": cuda_available,
        "runs": runs,
        "duration_s": round(time.perf_counter() - started, 3),
        "status": status,
        "errors": errors,
        "warnings": check.warnings,
    }
