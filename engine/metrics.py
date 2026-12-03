"""Performance metrics and result formatting.

Definitions (all times are MEDIANS over the measured repetitions, in ms):

  speedup S          = T_seq / T_mode
  CPU efficiency E   = S / P, P = OpenMP threads actually used
  GPU speedup        = T_seq / T_gpu_end_to_end      (default, includes H2D + D2H)
  GPU kernel speedup = T_seq / T_gpu_kernel          (reported separately)

No "GPU efficiency" is computed: there is no meaningful processor count P to
divide by (CUDA cores are not independent processors comparable to CPU
threads), so any such number would be invented.

Workload 6 (population fitness evaluation) adds ``throughput_mitems``
(P*N / compute median / 1e6), ``transfer_overhead`` (CUDA only:
(end-to-end - compute) / end-to-end, the share of a run spent outside the
kernels), the resident-table upload time, registers/local memory per
thread, the largest validation error ratio and the native memory estimate.

Only runs whose status is OK take part in performance comparisons. A run
that failed validation still shows its measured timings, but it gets no
speedup, efficiency or throughput, and it is never the speedup baseline:
a fast wrong answer is not a speedup.
"""
from __future__ import annotations

from typing import Iterable, Optional, Union

from .native import (HistBenchResult, MatmulBenchResult, McBenchResult, PopEvalBenchResult,
                     ReduceBenchResult, SortBenchResult, Status)

BenchResult = Union[MatmulBenchResult, ReduceBenchResult, HistBenchResult, SortBenchResult,
                    McBenchResult, PopEvalBenchResult]

# Mode numbers shared by every problem (see PclMode in pcl_api.h).
_SEQUENTIAL = 0
_OPENMP = 1


def speedup(t_reference_ms: float, t_ms: float) -> Optional[float]:
    if t_reference_ms is None or t_ms is None or t_reference_ms <= 0 or t_ms <= 0:
        return None
    return t_reference_ms / t_ms


def parallel_efficiency(s: Optional[float], processing_units: int) -> Optional[float]:
    if s is None or processing_units is None or processing_units <= 0:
        return None
    return s / processing_units


def summarize(results: Iterable[BenchResult]) -> list[dict]:
    """One row per mode with timings, speedups and efficiency.

    Works for every problem's result type (matrix multiplication, reduction,
    histogram). The sequential result (if present and OK) is the speedup
    baseline. Problem-specific columns (``gflops`` for matmul;
    ``throughput_gbs``/``sum`` for reduction; ``throughput_melems``/``bins``/
    ``max_bin_share``/``out_of_range`` for histogram; ``throughput_melems``/
    ``chunks``/``passes`` for sorting; ``inside``/``pi_estimate``/``std_error``
    for Monte Carlo; ``throughput_mitems``/``transfer_overhead``/
    ``table_upload_ms``/``regs_per_thread``/``local_bytes``/
    ``max_error_ratio``/``host_bytes``/``device_bytes`` for population
    fitness evaluation) are None where not applicable.
    """
    results = list(results)
    seq = next((r for r in results if int(r.mode) == _SEQUENTIAL and r.ok), None)
    t_seq = seq.compute.median_ms if seq else None

    rows = []
    for r in results:
        is_cuda = getattr(r.mode, "is_cuda", False)
        row = {
            "mode": getattr(r.mode, "label", f"invalid({int(r.mode)})"),
            "status": r.status.name,
            "valid": r.valid if r.validated else None,
            "threads": r.threads_used if not is_cuda else None,
            "compute_median_ms": None,   # CPU compute or GPU kernel-only
            "compute_min_ms": None,
            "compute_stddev_ms": None,
            "h2d_ms": None,
            "d2h_ms": None,
            "end_to_end_ms": None,
            "speedup": None,             # vs sequential, end-to-end
            "kernel_speedup": None,      # CUDA only, kernel-only
            "efficiency": None,          # OpenMP only
            "gflops": None,              # matmul: kernel/compute GFLOP/s
            "throughput_gbs": None,      # reduction: input bytes / compute time
            "throughput_melems": None,   # histogram: million input elements / s
            "bins": getattr(r, "bins", None),
            "max_bin_share": getattr(r, "max_bin_share", None) if r.ok else None,
            "out_of_range": getattr(r, "out_of_range", None) if r.ok else None,
            "chunks": getattr(r, "chunks", None) if int(r.mode) == _OPENMP else None,
            "passes": getattr(r, "passes", None) if is_cuda else None,
            "bits_per_pass": getattr(r, "bits_per_pass", None) if is_cuda else None,
            "inside": getattr(r, "inside", None) if r.ok else None,
            "pi_estimate": getattr(r, "pi_estimate", None) if r.ok else None,
            "std_error": getattr(r, "std_error", None) if r.ok else None,
            "max_abs_error": _abs_error(r) if r.validated else None,
            "tolerance": getattr(r, "tolerance", None) if r.validated else None,
            "sum": getattr(r, "sum", None) if r.ok else None,
            "kernel_launches": getattr(r, "kernel_launches", None) if is_cuda else None,
            "throughput_mitems": None,   # popeval: P*N / compute time, million item-candidates / s
            "transfer_overhead": None,   # popeval CUDA: (e2e - compute) / e2e
            "table_upload_ms": None,     # popeval CUDA: one-time resident-table upload
            "block_size": None,
            "grid_size": None,
            "regs_per_thread": None,
            "local_bytes": None,
            "max_error_ratio": None,     # popeval: largest |got-ref| / bound over measured runs
            "host_bytes": None,
            "device_bytes": None,
            "message": r.message,
        }
        if isinstance(r, PopEvalBenchResult):
            _popeval_columns(r, row, is_cuda)
        if r.status in (Status.OK, Status.VALIDATION_FAILED) and r.compute.samples > 0:
            # Measured timings are shown for both statuses ...
            row.update(
                compute_median_ms=r.compute.median_ms,
                compute_min_ms=r.compute.min_ms,
                compute_stddev_ms=r.compute.stddev_ms,
                end_to_end_ms=r.end_to_end.median_ms,
            )
            if is_cuda:
                # A phase with no samples did not happen (e.g. Monte Carlo has no
                # input upload) - show it as absent, not as a measured 0 ms.
                row.update(h2d_ms=r.h2d.median_ms if r.h2d.samples > 0 else None,
                           d2h_ms=r.d2h.median_ms if r.d2h.samples > 0 else None)
        if r.status == Status.OK and r.compute.samples > 0:
            # ... but only validated (OK) runs are compared for performance.
            row.update(
                gflops=getattr(r, "gflops", None),
                throughput_gbs=getattr(r, "throughput_gbs", None),
                throughput_melems=getattr(r, "throughput_melems", None),
                speedup=speedup(t_seq, r.end_to_end.median_ms),
            )
            if is_cuda:
                row["kernel_speedup"] = speedup(t_seq, r.compute.median_ms)
            if isinstance(r, PopEvalBenchResult):
                row["throughput_mitems"] = r.throughput_mitems
                if is_cuda and r.end_to_end.median_ms > 0:
                    row["transfer_overhead"] = 1.0 - r.compute.median_ms / r.end_to_end.median_ms
            if int(r.mode) == _OPENMP:
                row["efficiency"] = parallel_efficiency(row["speedup"], r.threads_used)
        rows.append(row)
    return rows


def _popeval_columns(r: PopEvalBenchResult, row: dict, is_cuda: bool) -> None:
    """Workload 6 fields that do not depend on the run being OK. Values the
    library did not produce (e.g. a CUDA run that never started) stay None."""
    started = r.compute.samples > 0
    row["max_error_ratio"] = r.max_error_ratio if r.validated else None
    row["host_bytes"] = r.host_bytes if r.host_bytes > 0 else None
    if is_cuda:
        row["device_bytes"] = r.device_bytes if r.device_bytes > 0 else None
        row["block_size"] = r.block_size if r.block_size > 0 else None
        row["grid_size"] = r.grid_size if r.grid_size > 0 else None
        row["regs_per_thread"] = r.regs_per_thread if r.regs_per_thread >= 0 and r.block_size > 0 else None
        row["local_bytes"] = r.local_bytes if r.local_bytes >= 0 and r.block_size > 0 else None
        if started and r.resolved.get("tables") == 1:
            row["table_upload_ms"] = r.table_upload_ms


def _abs_error(r: BenchResult) -> Optional[float]:
    if hasattr(r, "max_abs_error"):
        return r.max_abs_error
    if hasattr(r, "abs_error"):
        return r.abs_error
    return None   # histogram: integer counts are compared exactly


def _fmt(v, spec: str, none: str = "-") -> str:
    return none if v is None else format(v, spec)


def format_table(rows: list[dict]) -> str:
    """Plain-text table (milliseconds) for terminals and logs."""
    if any(r.get("throughput_mitems") is not None for r in rows):
        rate_key, rate_head, rate_note = ("throughput_mitems", "Mitem/s",
                                          "Mitem/s = P * N / compute median (million item-candidate "
                                          "evaluations per second)")
    elif any(r.get("throughput_melems") is not None for r in rows):
        rate_key, rate_head, rate_note = ("throughput_melems", "Melem/s",
                                          "Melem/s = n / compute median (million input elements per second)")
    elif any(r.get("throughput_gbs") is not None for r in rows):
        rate_key, rate_head, rate_note = ("throughput_gbs", "GB/s",
                                          "GB/s = n * 8 bytes / compute median (input read rate)")
    else:
        rate_key, rate_head, rate_note = ("gflops", "GFLOPS", None)
    header = (f"{'mode':<22} {'status':<18} {'thr':>4} {'compute ms':>11} {'H2D ms':>8} "
              f"{'D2H ms':>8} {'e2e ms':>10} {'speedup':>8} {'kern.sp':>8} {'effic.':>7} "
              f"{rate_head:>7} {'valid':>5}")
    lines = [header, "-" * len(header)]
    for r in rows:
        valid = "-" if r["valid"] is None else ("yes" if r["valid"] else "NO")
        lines.append(
            f"{r['mode']:<22} {r['status']:<18} {_fmt(r['threads'], 'd'):>4} "
            f"{_fmt(r['compute_median_ms'], '.4f'):>11} {_fmt(r['h2d_ms'], '.4f'):>8} "
            f"{_fmt(r['d2h_ms'], '.4f'):>8} {_fmt(r['end_to_end_ms'], '.4f'):>10} "
            f"{_fmt(r['speedup'], '.2f') + ('x' if r['speedup'] else ''):>8} "
            f"{_fmt(r['kernel_speedup'], '.2f') + ('x' if r['kernel_speedup'] else ''):>8} "
            f"{_fmt(r['efficiency'] and r['efficiency'] * 100, '.1f') + ('%' if r['efficiency'] else ''):>7} "
            f"{_fmt(r[rate_key], '.1f'):>7} {valid:>5}"
        )
        if r["status"] != "OK":
            lines.append(f"{'':<22} -> {r['message']}")
    lines.append("compute = CPU computation time or GPU kernel-only time; "
                 "speedup = T_seq / end-to-end time; effic. = speedup / OpenMP threads")
    if rate_note:
        lines.append(rate_note)
    return "\n".join(lines)
