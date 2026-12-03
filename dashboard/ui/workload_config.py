"""Workload registry and input validation (pure Python, no Streamlit).

Everything here mirrors what the native engine actually supports
(core/include/pcl_api.h and engine/runner.py). The limits are the native
limits, optionally tightened to keep interactive runs within seconds; every
tightened limit is documented next to the value.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from engine.native import (HIST_DEFAULT_RANGE, HIST_MAX_BINS, Distribution, HistMode, McMode, Mode,
                           ReduceMode, SortDistribution, SortMode)


@dataclass(frozen=True)
class ModeOption:
    value: int          # native mode number
    label: str          # label used by engine/metrics (e.g. "cuda_tiled")
    title: str          # human-readable name
    is_cuda: bool
    description: str


@dataclass(frozen=True)
class WorkloadSpec:
    key: str
    title: str
    short: str
    description: str
    modes: tuple[ModeOption, ...]
    throughput_key: Optional[str]     # metrics.summarize column
    throughput_unit: str
    size_label: str                   # meaning of the numeric "size" of a run
    notes: tuple[str, ...] = field(default_factory=tuple)

    def mode_by_label(self, label: str) -> ModeOption:
        for m in self.modes:
            if m.label == label:
                return m
        raise KeyError(label)


def _m(enum_member, title: str, description: str) -> ModeOption:
    return ModeOption(int(enum_member), enum_member.label, title, bool(enum_member.is_cuda), description)


WORKLOADS: dict[str, WorkloadSpec] = {
    "matmul": WorkloadSpec(
        key="matmul",
        title="Matrix Multiplication",
        short="C = A·B, float32, row-major",
        description="Dense single-precision matrix product C(m×n) = A(m×k)·B(k×n). Compute-bound: "
                    "2·m·n·k floating-point operations on 4·(mk + kn + mn) bytes.",
        modes=(
            _m(Mode.SEQUENTIAL, "Sequential CPU", "Cache-friendly i-p-j loop order, one thread."),
            _m(Mode.OPENMP, "OpenMP CPU", "Output rows split across threads with `parallel for`."),
            _m(Mode.CUDA_GLOBAL, "CUDA global memory", "One thread per output element, operands read from global memory."),
            _m(Mode.CUDA_TILED, "CUDA tiled shared memory", "16×16 tiles staged in shared memory; ~16× less global traffic."),
        ),
        throughput_key="gflops", throughput_unit="GFLOPS", size_label="matrix size",
        notes=("Validated element-wise against the sequential result with |x−ref| ≤ 1e-4·√k + 1e-4·|ref|.",),
    ),
    "reduction": WorkloadSpec(
        key="reduction",
        title="Reduction",
        short="Sum of n float64 values",
        description="Parallel sum of a float64 array with double-precision accumulation. Memory-bound: "
                    "one addition per 8 bytes read.",
        modes=(
            _m(ReduceMode.SEQUENTIAL, "Sequential CPU", "Left-to-right loop with one accumulator."),
            _m(ReduceMode.OPENMP, "OpenMP reduction", "`reduction(+:sum)` with private per-thread partial sums."),
            _m(ReduceMode.CUDA_BASIC, "CUDA basic reduction", "One element per thread, interleaved shared-memory tree, repeated passes."),
            _m(ReduceMode.CUDA_OPTIMIZED, "CUDA optimized reduction", "Grid-stride accumulation, warp shuffles, exactly two stages."),
        ),
        throughput_key="throughput_gbs", throughput_unit="GB/s", size_label="array length",
        notes=("Validated against a compensated (Neumaier) sum with a worst-case floating-point error bound.",),
    ),
    "histogram": WorkloadSpec(
        key="histogram",
        title="Histogram",
        short="Bin counts of n int32 values",
        description="Frequency count of int32 values over equal-width bins of [0, 1048575]. Concurrent "
                    "updates to the same bin create contention that depends on the data distribution.",
        modes=(
            _m(HistMode.SEQUENTIAL, "Sequential CPU", "Single pass with 64-bit counters."),
            _m(HistMode.OPENMP, "OpenMP thread-local", "Private histogram per thread, then a parallel merge."),
            _m(HistMode.CUDA_GLOBAL_ATOMIC, "CUDA global atomics", "One atomicAdd on a global counter per element."),
            _m(HistMode.CUDA_SHARED, "CUDA shared memory", "Per-warp sub-histograms in shared memory, one merge per block."),
        ),
        throughput_key="throughput_melems", throughput_unit="Melem/s", size_label="input length",
        notes=("Every bin and the out-of-range count must match the reference exactly.",),
    ),
    "sorting": WorkloadSpec(
        key="sorting",
        title="Sorting",
        short="Ascending sort of n int32 keys",
        description="Sorting of signed 32-bit integers. Comparison sorting on the CPU versus LSD radix "
                    "sorting on the GPU.",
        modes=(
            _m(SortMode.SEQUENTIAL, "Sequential std::sort", "Introsort, O(n log n)."),
            _m(SortMode.OPENMP, "OpenMP chunk sort + merge", "Chunks sorted in parallel, merge-path parallel merge rounds."),
            _m(SortMode.CUDA_RADIX_BASIC, "CUDA basic radix sort", "32 passes of 1 bit: flags, device scan, split scatter."),
            _m(SortMode.CUDA_RADIX_OPTIMIZED, "CUDA optimized radix sort", "8 passes of 4 bits: tile histograms, scan, shared-memory local sort."),
        ),
        throughput_key="throughput_melems", throughput_unit="Mkeys/s", size_label="input length",
        notes=("Output must equal the reference, be non-decreasing and be a permutation of the input.",),
    ),
    "monte_carlo": WorkloadSpec(
        key="monte_carlo",
        title="Monte Carlo π",
        short="π ≈ 4·inside/N",
        description="Counts integer points (x, y) ∈ [0, 2³¹)² with x² + y² ≤ 2⁶², generated by a "
                    "counter-based SplitMix64 generator. Embarrassingly parallel and compute-bound.",
        modes=(
            _m(McMode.SEQUENTIAL, "Sequential CPU", "One loop with a 64-bit hit counter."),
            _m(McMode.OPENMP, "OpenMP CPU", "`reduction(+:inside)` with a static schedule."),
            _m(McMode.CUDA, "CUDA", "Grid-stride kernel, warp-shuffle reduction, one atomic per block."),
        ),
        throughput_key="throughput_melems", throughput_unit="Msamples/s", size_label="samples",
        notes=("All modes evaluate identical samples, so the inside count must match exactly. "
               "Accuracy depends on N and the seed, never on the implementation.",),
    ),
}

WORKLOAD_ORDER = ("matmul", "reduction", "histogram", "sorting", "monte_carlo")

# --------------------------------------------------------------- parameters
MATMUL_PRESETS = (128, 256, 512, 1024, 2048)
REDUCTION_PRESETS = (10_000, 100_000, 1_000_000, 10_000_000, 50_000_000)
HISTOGRAM_PRESETS = (10_000, 100_000, 1_000_000, 10_000_000)
SORTING_PRESETS = (10_000, 100_000, 1_000_000, 10_000_000)
MC_PRESETS = (100_000, 1_000_000, 10_000_000, 100_000_000, 1_000_000_000)
HIST_BIN_PRESETS = (16, 64, 256, 1024)
THREAD_PRESETS = (1, 2, 4, 6, 8, 12, 16)
REDUCTION_INPUTS = ("random", "zeros", "ones", "alternating")
HIST_DISTRIBUTIONS = tuple(d.label for d in Distribution)
SORT_DISTRIBUTIONS = tuple(d.label for d in SortDistribution)

# Interactive limits. Native limits are larger; these keep a single run (all
# modes, a few repetitions, including the untimed sequential reference) within
# tens of seconds on a laptop and within GPU memory.
LIMITS: dict[str, Any] = {
    "matmul_dim": 4096,            # native: each matrix < 2^31 elements
    "reduction_n": 100_000_000,    # 800 MB of float64; native: any n >= 1
    "histogram_n": 100_000_000,    # native: <= 2^31 - 1
    "sorting_n": 50_000_000,       # std::sort of 5e7 keys ~ 5 s per repetition
    "mc_samples": 10_000_000_000,  # native: <= 2^62; larger risks the ~2 s Windows GPU watchdog
    "threads": 64,
    "repetitions": 50,
    "warmup": 10,
    "max_runs": 40,                # configurations per experiment
    "seed": 2**63 - 1,
}


@dataclass
class ValidationResult:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def _check_int(v: Result, name: str, value: Any, lo: int, hi: int) -> Optional[int]:
    try:
        iv = int(value)
    except (TypeError, ValueError):
        v.errors.append(f"{name} must be an integer (got {value!r}).")
        return None
    if isinstance(value, float) and not float(value).is_integer():
        v.errors.append(f"{name} must be an integer (got {value!r}).")
        return None
    if iv < lo or iv > hi:
        v.errors.append(f"{name} must be between {lo:,} and {hi:,} (got {iv:,}).")
        return None
    return iv


Result = ValidationResult  # alias used in type hints above


def validate_config(workload: str, cfg: dict, cuda_available: bool) -> ValidationResult:
    """Checks a workspace configuration against engine constraints.

    ``cfg`` keys (all workloads): modes (list of labels), threads (list),
    repetitions, warmup (None or int), seed; plus the workload parameters
    produced by the workspace form. Returns errors (block execution) and
    warnings (shown, do not block).
    """
    v = ValidationResult()
    if workload not in WORKLOADS:
        v.errors.append(f"Unknown workload {workload!r}.")
        return v
    spec = WORKLOADS[workload]

    # ---- algorithm selection
    modes = list(cfg.get("modes") or [])
    if not modes:
        v.errors.append("Select at least one algorithm.")
    valid_labels = {m.label for m in spec.modes}
    for label in modes:
        if label not in valid_labels:
            v.errors.append(f"{label!r} is not an implementation of {spec.title}.")
        elif spec.mode_by_label(label).is_cuda and not cuda_available:
            v.errors.append(f"{spec.mode_by_label(label).title} needs CUDA, which is unavailable.")
    if modes and "sequential" not in modes:
        v.warnings.append("Sequential CPU is not selected: speedup and OpenMP efficiency cannot be "
                          "computed (they are shown as unavailable, not estimated).")

    # ---- common parameters
    threads = list(cfg.get("threads") or [])
    if "openmp" in modes and not threads:
        v.errors.append("Choose at least one OpenMP thread count.")
    for t in threads:
        _check_int(v, "OpenMP threads", t, 1, LIMITS["threads"])
    _check_int(v, "Repetitions", cfg.get("repetitions"), 1, LIMITS["repetitions"])
    if cfg.get("warmup") is not None:
        _check_int(v, "Warm-up runs", cfg.get("warmup"), 0, LIMITS["warmup"])
    _check_int(v, "Seed", cfg.get("seed", 0), 0, LIMITS["seed"])

    # ---- workload parameters
    if workload == "matmul":
        dims = cfg.get("dims") or []
        if not dims:
            v.errors.append("Choose at least one matrix size.")
        for d in dims:
            m, n, k = d
            ok = all(_check_int(v, name, val, 1, LIMITS["matmul_dim"]) is not None
                     for name, val in (("m", m), ("n", n), ("k", k)))
            if ok and max(m, n, k) >= 2048:
                v.warnings.append(f"{m}×{k}·{k}×{n}: the sequential reference alone takes several seconds.")
    elif workload in ("reduction", "histogram", "sorting"):
        lengths = cfg.get("lengths") or []
        if not lengths:
            v.errors.append("Choose at least one input length.")
        cap = LIMITS[f"{workload}_n"]
        for n in lengths:
            _check_int(v, "Input length", n, 1, cap)
        if workload == "reduction" and cfg.get("input_kind", "random") not in REDUCTION_INPUTS:
            v.errors.append(f"Unknown reduction input {cfg.get('input_kind')!r}.")
        if workload == "histogram":
            bins = cfg.get("bins") or []
            if not bins:
                v.errors.append("Choose at least one bin count.")
            width = HIST_DEFAULT_RANGE[1] - HIST_DEFAULT_RANGE[0] + 1
            for b in bins:
                _check_int(v, "Bin count", b, 1, min(HIST_MAX_BINS, width))
            dists = cfg.get("distributions") or []
            if not dists:
                v.errors.append("Choose at least one input distribution.")
            for d in dists:
                if d not in HIST_DISTRIBUTIONS:
                    v.errors.append(f"Unknown histogram distribution {d!r}.")
        if workload == "sorting":
            dists = cfg.get("distributions") or []
            if not dists:
                v.errors.append("Choose at least one dataset.")
            for d in dists:
                if d not in SORT_DISTRIBUTIONS:
                    v.errors.append(f"Unknown sorting dataset {d!r}.")
            if any(int(n) > 10_000_000 for n in lengths if str(n).lstrip("-").isdigit()):
                v.warnings.append("Sorting more than 10⁷ keys: std::sort takes about a second per repetition.")
    elif workload == "monte_carlo":
        samples = cfg.get("samples") or []
        if not samples:
            v.errors.append("Choose at least one sample count.")
        for n in samples:
            _check_int(v, "Samples", n, 1, LIMITS["mc_samples"])
        block = cfg.get("cuda_block", 0)
        b = _check_int(v, "CUDA block size", block, 0, 1024)
        if b not in (None, 0) and (b < 32 or b % 32 != 0):
            v.errors.append("CUDA block size must be 0 (default 256) or a multiple of 32 in [32, 1024].")
        _check_int(v, "CUDA grid size", cfg.get("cuda_grid", 0), 0, 1_000_000)
        if any(int(n) >= 1_000_000_000 for n in samples if str(n).isdigit()) and "sequential" in modes:
            v.warnings.append("≥ 10⁹ samples: the sequential CPU run takes several seconds per repetition.")

    if v.ok and count_runs(workload, cfg) > LIMITS["max_runs"]:
        v.errors.append(f"This configuration expands to {count_runs(workload, cfg)} runs; "
                        f"the limit is {LIMITS['max_runs']}. Reduce the number of sweep values.")
    return v


def count_runs(workload: str, cfg: dict) -> int:
    """Number of (configuration x thread count) runs a config expands to.
    Thread counts only multiply the runs when OpenMP is selected."""
    threads = max(1, len(cfg.get("threads") or [1])) if "openmp" in (cfg.get("modes") or []) else 1
    if workload == "matmul":
        sizes = len(cfg.get("dims") or [])
    elif workload == "reduction":
        sizes = len(cfg.get("lengths") or [])
    elif workload == "histogram":
        sizes = (len(cfg.get("lengths") or []) * len(cfg.get("bins") or [])
                 * len(cfg.get("distributions") or []))
    elif workload == "sorting":
        sizes = len(cfg.get("lengths") or []) * len(cfg.get("distributions") or [])
    else:
        sizes = len(cfg.get("samples") or [])
    return sizes * threads


def parse_int_list(text: str) -> tuple[list[int], list[str]]:
    """Parses '1000, 2e6, 5_000' into integers. Returns (values, errors)."""
    values, errors = [], []
    for token in (text or "").replace(";", ",").split(","):
        token = token.strip().replace("_", "").replace(" ", "")
        if not token:
            continue
        try:
            f = float(token)
            if not f.is_integer():
                raise ValueError
            values.append(int(f))
        except ValueError:
            errors.append(f"'{token}' is not a whole number.")
    return values, errors


def visible_modes(workload: str, cuda_available: bool) -> list[ModeOption]:
    """Modes offered in the UI: CUDA variants are hidden when CUDA is unavailable."""
    return [m for m in WORKLOADS[workload].modes if cuda_available or not m.is_cuda]
