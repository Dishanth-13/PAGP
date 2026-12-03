"""Experiment history helpers (pure Python + pandas, no Streamlit).

The history itself is a list of experiment records (dicts produced by
execution.run_experiment) kept in st.session_state by the pages. This module
flattens it to one table row per (experiment, run, mode), exports CSV and
detects configuration differences for comparisons. Missing metrics stay
missing (NaN / empty CSV cell) - they are never replaced by 0.
"""
from __future__ import annotations

import io
from typing import Iterable, Optional

import pandas as pd

from .workload_config import WORKLOADS

# Columns of the flat table, in display order.
FLAT_COLUMNS = [
    "experiment_id", "created", "workload", "run", "size", "mode", "mode_title", "is_cuda",
    "threads", "status", "valid",
    "compute_median_ms", "compute_min_ms", "compute_stddev_ms",
    "h2d_ms", "d2h_ms", "end_to_end_ms",
    "speedup", "kernel_speedup", "efficiency",
    "throughput", "throughput_unit",
    "m", "n", "k", "bins", "distribution", "input", "samples", "seed", "repetitions",
    "max_bin_share", "pi_estimate", "std_error", "abs_error",
    # population fitness evaluation (None for the other workloads)
    "population", "table_kind", "population_kind", "variant",
    "omp_strategy", "omp_schedule", "cand_tile", "layout", "gene_bytes", "tables", "block_reduce",
    "final_reduce", "block_size", "grid_size", "regs_per_thread", "local_bytes", "table_upload_ms",
    "max_error_ratio", "host_bytes", "device_bytes",
    "transfer_overhead", "message",
]

_RESOLVED_KEYS = ("omp_strategy", "omp_schedule", "cand_tile", "layout", "gene_bytes", "tables",
                  "block_reduce", "final_reduce")
_SWITCH_NAMES = {"omp_strategy": {1: "pop", 2: "item"}, "omp_schedule": {1: "static", 2: "dynamic"},
                 "cand_tile": None, "layout": {1: "AoS", 2: "SoA"}, "gene_bytes": {1: "u8", 4: "i32"},
                 "tables": {1: "resident", 2: "re-upload"}, "block_reduce": {1: "tree", 2: "shuffle"},
                 "final_reduce": {1: "2-stage", 2: "atomics"}}


def variant_label(mode: str, resolved: dict, block_size=None) -> str:
    """Short description of the switches a popeval mode actually ran with
    (from the engine's resolved spec, not from the request)."""
    if not resolved:
        return ""
    if mode == "openmp":
        return (f"{_SWITCH_NAMES['omp_strategy'].get(resolved.get('omp_strategy'), '?')}/"
                f"{_SWITCH_NAMES['omp_schedule'].get(resolved.get('omp_schedule'), '?')}")
    if mode == "cuda_optimized":
        parts = [f"T{resolved.get('cand_tile')}"]
        for key in ("layout", "gene_bytes", "tables", "block_reduce", "final_reduce"):
            parts.append(_SWITCH_NAMES[key].get(resolved.get(key), "?"))
        if block_size:
            parts.append(f"b{block_size}")
        return " ".join(parts)
    if mode == "cuda_basic":
        return f"S0 b{block_size}" if block_size else "S0"
    return ""


def next_experiment_id(history: list[dict]) -> str:
    used = [int(e["id"].split("-")[-1]) for e in history if str(e.get("id", "")).startswith("EXP-")]
    return f"EXP-{(max(used) + 1 if used else 1):04d}"


def add_experiment(history: list[dict], record: dict) -> list[dict]:
    """Returns a new list with `record` appended (newest last)."""
    return [*history, record]


def filter_history(history: list[dict], workload: Optional[str] = None) -> list[dict]:
    return [e for e in history if workload in (None, "all") or e["workload"] == workload]


def flatten(history: Iterable[dict]) -> pd.DataFrame:
    """One row per (experiment, run, mode) with every metric as a column."""
    records = []
    for exp in history:
        spec = WORKLOADS.get(exp["workload"])
        for run in exp["runs"]:
            p = run["params"]
            extra = run.get("extra", {})
            for row in run["rows"]:
                mode = row["mode"]
                try:
                    mode_opt = spec.mode_by_label(mode) if spec else None
                except KeyError:
                    mode_opt = None
                tput_key = spec.throughput_key if spec else None
                resolved = (extra.get("resolved") or {}).get(mode) or {}
                is_cuda = bool(mode_opt.is_cuda) if mode_opt else False
                overhead = row.get("transfer_overhead")
                if (overhead is None and is_cuda and row.get("status") == "OK"
                        and row.get("compute_median_ms") and row.get("end_to_end_ms")):
                    # same definition as metrics.summarize for Workload 6: (e2e - compute) / e2e
                    overhead = 1.0 - row["compute_median_ms"] / row["end_to_end_ms"]
                records.append({
                    "experiment_id": exp["id"],
                    "created": exp["created"],
                    "workload": exp["workload"],
                    "run": run["label"],
                    "size": run.get("size"),
                    "mode": mode,
                    "mode_title": mode_opt.title if mode_opt else mode,
                    "is_cuda": bool(mode_opt.is_cuda) if mode_opt else None,
                    "threads": row.get("threads") if row.get("threads") is not None else None,
                    "status": row.get("status"),
                    "valid": row.get("valid"),
                    "compute_median_ms": row.get("compute_median_ms"),
                    "compute_min_ms": row.get("compute_min_ms"),
                    "compute_stddev_ms": row.get("compute_stddev_ms"),
                    "h2d_ms": row.get("h2d_ms"),
                    "d2h_ms": row.get("d2h_ms"),
                    "end_to_end_ms": row.get("end_to_end_ms"),
                    "speedup": row.get("speedup"),
                    "kernel_speedup": row.get("kernel_speedup"),
                    "efficiency": row.get("efficiency"),
                    "throughput": row.get(tput_key) if tput_key else None,
                    "throughput_unit": spec.throughput_unit if spec else None,
                    "m": p.get("m"), "n": p.get("n"), "k": p.get("k"),
                    "bins": p.get("bins"), "distribution": p.get("distribution"),
                    "input": p.get("input"), "samples": p.get("samples"),
                    "seed": exp.get("seed"), "repetitions": exp.get("repetitions"),
                    "max_bin_share": row.get("max_bin_share"),
                    "pi_estimate": row.get("pi_estimate"),
                    "std_error": row.get("std_error"),
                    "abs_error": extra.get("abs_error") if exp["workload"] == "monte_carlo"
                    else row.get("max_abs_error"),
                    "population": p.get("population"),
                    "table_kind": p.get("table_kind"),
                    "population_kind": p.get("population_kind"),
                    "variant": variant_label(mode, resolved, row.get("block_size")),
                    **{k: resolved.get(k) for k in _RESOLVED_KEYS},
                    "block_size": row.get("block_size"),
                    "grid_size": row.get("grid_size"),
                    "regs_per_thread": row.get("regs_per_thread"),
                    "local_bytes": row.get("local_bytes"),
                    "table_upload_ms": row.get("table_upload_ms"),
                    "max_error_ratio": row.get("max_error_ratio"),
                    "host_bytes": row.get("host_bytes"),
                    "device_bytes": row.get("device_bytes"),
                    "transfer_overhead": overhead,
                    "message": row.get("message"),
                })
    df = pd.DataFrame.from_records(records, columns=FLAT_COLUMNS)
    # Numeric columns: None -> NaN (missing), never 0.
    for col in ("size", "threads", "compute_median_ms", "compute_min_ms", "compute_stddev_ms", "h2d_ms",
                "d2h_ms", "end_to_end_ms", "speedup", "kernel_speedup", "efficiency", "throughput",
                "m", "n", "k", "bins", "samples", "max_bin_share", "pi_estimate", "std_error", "abs_error",
                "population", "cand_tile", "layout", "gene_bytes", "tables", "block_reduce", "final_reduce",
                "omp_strategy", "omp_schedule", "block_size", "grid_size", "regs_per_thread", "local_bytes",
                "table_upload_ms", "max_error_ratio", "host_bytes", "device_bytes", "transfer_overhead"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def to_csv(history: Iterable[dict]) -> str:
    """CSV text of the flat table (missing values are empty cells)."""
    buf = io.StringIO()
    flatten(history).to_csv(buf, index=False, float_format="%.6g")
    return buf.getvalue()


def summary_table(history: Iterable[dict]) -> pd.DataFrame:
    """One row per experiment for the history browser (numbers stay numeric
    so the table can be sorted; a missing value stays empty)."""
    rows = []
    for e in history:
        n_rows = sum(len(r["rows"]) for r in e["runs"])
        valid = sum(1 for r in e["runs"] for row in r["rows"] if row.get("valid"))
        oks = [row for r in e["runs"] for row in r["rows"] if row.get("status") == "OK"]
        speed = [row["speedup"] for row in oks if row.get("speedup") is not None and row["mode"] != "sequential"]
        e2e = [row["end_to_end_ms"] for row in oks if row.get("end_to_end_ms") is not None]
        labels = [r["label"] for r in e["runs"]]
        rows.append({
            "ID": e["id"],
            "Time": e["created"],
            "Workload": e["workload_title"],
            "Inputs": "; ".join(labels[:3]) + (f" (+{len(labels) - 3})" if len(labels) > 3 else ""),
            "Algorithms": ", ".join(e["modes"]),
            "Runs": len(e["runs"]),
            "Results valid": f"{valid}/{n_rows}",
            "Best speedup": max(speed) if speed else None,
            "Fastest e2e (ms)": min(e2e) if e2e else None,
            "Status": e["status"],
            "Duration (s)": e["duration_s"],
        })
    return pd.DataFrame(rows, columns=["ID", "Time", "Workload", "Inputs", "Algorithms", "Runs", "Results valid",
                                       "Best speedup", "Fastest e2e (ms)", "Status", "Duration (s)"])


# Parameters that make two runs of the same workload comparable.
_CONFIG_KEYS = {
    "matmul": ("m", "n", "k"),
    "reduction": ("n", "input"),
    "histogram": ("n", "bins", "distribution"),
    "sorting": ("n", "distribution"),
    "monte_carlo": ("samples",),
    "popeval": ("n", "population", "table_kind", "population_kind", "options"),
}


def config_differences(runs: list[dict], workload: str) -> dict[str, list]:
    """Parameters that differ between the given runs (plus seed / repetitions /
    threads). Empty dict means the runs used identical configurations."""
    keys = _CONFIG_KEYS.get(workload, ())
    diffs: dict[str, list] = {}
    for key in keys:
        values = sorted({str(r["params"].get(key)) for r in runs})
        if len(values) > 1:
            diffs[key] = values
    for key in ("seed", "repetitions", "threads"):
        values = sorted({str(r.get(key)) for r in runs if r.get(key) is not None})
        if len(values) > 1:
            diffs[key] = values
    return diffs


def runs_for(history: list[dict], experiment_ids: list[str]) -> list[dict]:
    """Runs of the chosen experiments, annotated with experiment-level fields."""
    out = []
    for e in history:
        if e["id"] in experiment_ids:
            for r in e["runs"]:
                out.append({**r, "experiment_id": e["id"], "seed": e["seed"],
                            "repetitions": e["repetitions"]})
    return out
