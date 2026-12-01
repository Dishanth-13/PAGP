"""Experiment runner: generates deterministic inputs, computes a reference
once, benchmarks each requested mode and returns the results.

Command line:
    # matrix multiplication (default problem, Phase 1)
    python -m engine.runner --m 1024 --n 1024 --k 1024 --threads 8 --reps 5

    # sum reduction (Phase 2); several lengths form a sweep
    python -m engine.runner --problem reduction --lengths 1000,1000000,10000000 --reps 10

    # histogram (Phase 3); lengths x bins x distributions form a sweep
    python -m engine.runner --problem histogram --lengths 1000000,10000000 --bins 16,256,1024 \
        --distribution all --reps 10

    # sorting (Phase 4); lengths x distributions form a sweep
    python -m engine.runner --problem sorting --lengths 1000000,10000000 --distribution all \
        --threads 8 --reps 5 --warmup 1

    # Monte Carlo pi (Phase 5); several sample counts form a sweep
    python -m engine.runner --problem monte_carlo --samples 1000000,100000000 --seed 7 \
        --threads 8 --reps 5
"""
from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

from . import metrics
from .native import (HIST_DEFAULT_RANGE, Distribution, HistBenchResult, HistMode,
                     MatmulBenchResult, McBenchResult, McMode, Mode, NativeEngine,
                     ReduceBenchResult, ReduceMode, SortBenchResult, SortDistribution, SortMode,
                     Status, TimingStats, load)

DEFAULT_SEED = 20251201
ALL_MODES = (Mode.SEQUENTIAL, Mode.OPENMP, Mode.CUDA_GLOBAL, Mode.CUDA_TILED)
ALL_REDUCE_MODES = (ReduceMode.SEQUENTIAL, ReduceMode.OPENMP,
                    ReduceMode.CUDA_BASIC, ReduceMode.CUDA_OPTIMIZED)
REDUCE_INPUTS = ("random", "zeros", "ones", "alternating")
ALL_HIST_MODES = (HistMode.SEQUENTIAL, HistMode.OPENMP,
                  HistMode.CUDA_GLOBAL_ATOMIC, HistMode.CUDA_SHARED)
ALL_SORT_MODES = (SortMode.SEQUENTIAL, SortMode.OPENMP,
                  SortMode.CUDA_RADIX_BASIC, SortMode.CUDA_RADIX_OPTIMIZED)
ALL_MC_MODES = (McMode.SEQUENTIAL, McMode.OPENMP, McMode.CUDA)

_EMPTY = TimingStats(0.0, 0.0, 0.0, 0.0, 0.0, 0)


# ====================================================== matrix multiplication
@dataclass
class MatmulExperiment:
    m: int
    n: int
    k: int
    seed: int
    repetitions: int
    threads_requested: int
    cuda_available: bool
    cuda_message: str
    results: list[MatmulBenchResult] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)

    def summary_rows(self) -> list[dict]:
        return metrics.summarize(self.results)


def _unavailable(mode: Mode, m: int, n: int, k: int, status: Status, message: str) -> MatmulBenchResult:
    """Explicit 'not executed' result - carries no timings at all."""
    return MatmulBenchResult(
        mode=mode, status=status, message=message, m=m, n=n, k=k, threads_used=0,
        warmup_runs=0, validated=False, valid=False, mismatches=0, max_abs_error=0.0,
        max_rel_error=0.0, rel_tol=0.0, abs_tol=0.0, setup_ms=0.0, gflops=0.0,
        compute=_EMPTY, h2d=_EMPTY, d2h=_EMPTY, end_to_end=_EMPTY,
    )


def run_matmul_experiment(
    m: int,
    n: int,
    k: int,
    *,
    modes: Sequence[Mode] = ALL_MODES,
    threads: int = 0,
    repetitions: int = 5,
    cpu_warmup: int = 1,
    gpu_warmup: int = 2,
    seed: int = DEFAULT_SEED,
    validate: bool = True,
    engine: Optional[NativeEngine] = None,
) -> MatmulExperiment:
    """Runs matrix multiplication C(m x n) = A(m x k) @ B(k x n) in each mode.

    All modes receive the same A and B (generated natively from ``seed``) and
    are validated against the same sequential reference.
    """
    if min(m, n, k) <= 0:
        raise ValueError("m, n and k must be positive")
    if repetitions < 1:
        raise ValueError("repetitions must be >= 1")
    eng = engine or load()

    probe = eng.cuda_probe()
    exp = MatmulExperiment(m=m, n=n, k=k, seed=seed, repetitions=repetitions,
                           threads_requested=threads, cuda_available=probe.available,
                           cuda_message=probe.message)

    a = eng.fill_uniform((m, k), seed)
    b = eng.fill_uniform((k, n), seed + 1)
    reference = eng.matmul_compute(Mode.SEQUENTIAL, a, b) if validate else None

    for mode in modes:
        mode = Mode(mode)
        if mode.is_cuda and not probe.available:
            exp.results.append(_unavailable(mode, m, n, k, Status.CUDA_UNAVAILABLE,
                                            f"CUDA unavailable: {probe.message}"))
            continue
        exp.results.append(eng.matmul_benchmark(
            mode, a, b,
            repetitions=repetitions,
            warmup_runs=gpu_warmup if mode.is_cuda else cpu_warmup,
            threads=threads,
            validate=validate,
            reference=reference,
        ))
    return exp


# ============================================================== sum reduction
@dataclass
class ReductionExperiment:
    n: int
    input_kind: str
    seed: int
    repetitions: int
    threads_requested: int
    cuda_available: bool
    cuda_message: str
    reference_sum: Optional[float] = None
    reference_sum_abs: Optional[float] = None
    results: list[ReduceBenchResult] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)

    def summary_rows(self) -> list[dict]:
        return metrics.summarize(self.results)


def make_reduction_input(n: int, kind: str = "random", seed: int = DEFAULT_SEED,
                         engine: Optional[NativeEngine] = None) -> np.ndarray:
    """Deterministic float64 input vector.

    random      : uniform [-1, 1) from the native counter-based generator
    zeros       : all 0.0
    ones        : all 1.0 (repeated value; exact sum n)
    alternating : +v, -v, +v, ... with v from the generator (sum is 0 or v)
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if kind == "random":
        return (engine or load()).fill_uniform_f64(n, seed)
    if kind == "zeros":
        return np.zeros(n, dtype=np.float64)
    if kind == "ones":
        return np.ones(n, dtype=np.float64)
    if kind == "alternating":
        v = (engine or load()).fill_uniform_f64((n + 1) // 2, seed)
        x = np.empty(n, dtype=np.float64)
        x[0::2] = v
        x[1::2] = -v[: n // 2]
        return x
    raise ValueError(f"unknown input kind {kind!r}; choose from {REDUCE_INPUTS}")


def _reduce_unavailable(mode: ReduceMode, n: int, message: str) -> ReduceBenchResult:
    """Explicit 'not executed' result for a CUDA mode - no timings, no sum."""
    return ReduceBenchResult(
        mode=mode, status=Status.CUDA_UNAVAILABLE, message=message, n=n, threads_used=0,
        warmup_runs=0, validated=False, valid=False, sum=0.0, reference_sum=0.0,
        abs_error=0.0, tolerance=0.0, setup_ms=0.0, throughput_gbs=0.0,
        compute=_EMPTY, h2d=_EMPTY, d2h=_EMPTY, end_to_end=_EMPTY,
    )


def run_reduction_experiment(
    n: int,
    *,
    modes: Sequence[ReduceMode] = ALL_REDUCE_MODES,
    threads: int = 0,
    repetitions: int = 10,
    cpu_warmup: int = 1,
    gpu_warmup: int = 2,
    seed: int = DEFAULT_SEED,
    input_kind: str = "random",
    x: Optional[np.ndarray] = None,
    validate: bool = True,
    engine: Optional[NativeEngine] = None,
) -> ReductionExperiment:
    """Sums one float64 array with each requested mode.

    Every mode receives the very same array (``x`` if given, otherwise a
    deterministic one built from ``input_kind`` and ``seed``) and is validated
    against the same compensated reference sum. CUDA modes are reported as
    CUDA_UNAVAILABLE (never replaced by a CPU run) when no device works.
    """
    if repetitions < 1:
        raise ValueError("repetitions must be >= 1")
    eng = engine or load()
    if x is None:
        x = make_reduction_input(n, input_kind, seed, eng)
    else:
        x = np.ascontiguousarray(x, dtype=np.float64)
        n = int(x.size)
        input_kind = "user"

    probe = eng.cuda_probe()
    exp = ReductionExperiment(n=n, input_kind=input_kind, seed=seed, repetitions=repetitions,
                              threads_requested=threads, cuda_available=probe.available,
                              cuda_message=probe.message)
    reference = None
    if validate:
        exp.reference_sum, exp.reference_sum_abs = eng.reduce_reference(x)
        reference = exp.reference_sum

    for mode in modes:
        mode = ReduceMode(mode)
        if mode.is_cuda and not probe.available:
            exp.results.append(_reduce_unavailable(mode, n, f"CUDA unavailable: {probe.message}"))
            continue
        exp.results.append(eng.reduce_benchmark(
            mode, x,
            repetitions=repetitions,
            warmup_runs=gpu_warmup if mode.is_cuda else cpu_warmup,
            threads=threads,
            validate=validate,
            reference=reference,
        ))
    return exp


# ================================================================== histogram
@dataclass
class HistogramExperiment:
    n: int
    bins: int
    value_range: tuple
    distribution: str
    seed: int
    repetitions: int
    threads_requested: int
    cuda_available: bool
    cuda_message: str
    reference: Optional[np.ndarray] = None      # sequential counts (uint64)
    reference_out_of_range: Optional[int] = None
    results: list[HistBenchResult] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)

    def summary_rows(self) -> list[dict]:
        return metrics.summarize(self.results)


def _hist_unavailable(mode: HistMode, n: int, bins: int, value_range, message: str) -> HistBenchResult:
    """Explicit 'not executed' result for a CUDA mode - no timings, no counts."""
    return HistBenchResult(
        mode=mode, status=Status.CUDA_UNAVAILABLE, message=message, n=n, bins=bins,
        min_value=value_range[0], max_value=value_range[1], threads_used=0, warmup_runs=0,
        validated=False, valid=False, mismatched_bins=0, total_count=0, out_of_range=0,
        max_bin_count=0, setup_ms=0.0, throughput_melems=0.0,
        compute=_EMPTY, h2d=_EMPTY, d2h=_EMPTY, end_to_end=_EMPTY,
    )


def run_histogram_experiment(
    n: int,
    bins: int = 256,
    *,
    distribution: Distribution = Distribution.UNIFORM,
    value_range=HIST_DEFAULT_RANGE,
    modes: Sequence[HistMode] = ALL_HIST_MODES,
    threads: int = 0,
    repetitions: int = 10,
    cpu_warmup: int = 1,
    gpu_warmup: int = 2,
    seed: int = DEFAULT_SEED,
    x: Optional[np.ndarray] = None,
    validate: bool = True,
    return_counts: bool = False,
    engine: Optional[NativeEngine] = None,
) -> HistogramExperiment:
    """Histogram of one int32 array with each requested mode.

    Every mode receives the very same array (``x`` if given, otherwise a
    deterministic one drawn from ``distribution`` over ``value_range``) and
    every bin is compared exactly with the same sequential reference. CUDA
    modes are reported as CUDA_UNAVAILABLE (never replaced by a CPU run) when
    no device works.
    """
    if repetitions < 1:
        raise ValueError("repetitions must be >= 1")
    eng = engine or load()
    dist = Distribution(distribution)
    dist_label = dist.label
    if x is None:
        x = eng.hist_generate(n, dist, value_range, seed)
    else:
        x = np.ascontiguousarray(x, dtype=np.int32)
        n = int(x.size)
        dist_label = "user"

    probe = eng.cuda_probe()
    exp = HistogramExperiment(n=n, bins=bins, value_range=tuple(value_range), distribution=dist_label,
                              seed=seed, repetitions=repetitions, threads_requested=threads,
                              cuda_available=probe.available, cuda_message=probe.message)
    if validate:
        exp.reference, exp.reference_out_of_range = eng.hist_compute(
            HistMode.SEQUENTIAL, x, bins, value_range)

    for mode in modes:
        mode = HistMode(mode)
        if mode.is_cuda and not probe.available:
            exp.results.append(_hist_unavailable(mode, n, bins, value_range,
                                                 f"CUDA unavailable: {probe.message}"))
            continue
        exp.results.append(eng.hist_benchmark(
            mode, x, bins, value_range,
            repetitions=repetitions,
            warmup_runs=gpu_warmup if mode.is_cuda else cpu_warmup,
            threads=threads,
            validate=validate,
            reference=exp.reference,
            return_counts=return_counts,
        ))
    return exp


# ==================================================================== sorting
@dataclass
class SortingExperiment:
    n: int
    distribution: str
    seed: int
    repetitions: int
    threads_requested: int
    cuda_available: bool
    cuda_message: str
    reference: Optional[np.ndarray] = None      # std::sort-equivalent ascending order
    results: list[SortBenchResult] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)

    def summary_rows(self) -> list[dict]:
        return metrics.summarize(self.results)


def _sort_unavailable(mode: SortMode, n: int, message: str) -> SortBenchResult:
    """Explicit 'not executed' result for a CUDA mode - no timings, no output."""
    return SortBenchResult(
        mode=mode, status=Status.CUDA_UNAVAILABLE, message=message, n=n, threads_used=0,
        warmup_runs=0, validated=False, valid=False, matches_reference=False, is_sorted=False,
        is_permutation=False, mismatches=0, first_mismatch=-1, setup_ms=0.0,
        throughput_melems=0.0, compute=_EMPTY, h2d=_EMPTY, d2h=_EMPTY, end_to_end=_EMPTY,
    )


def run_sorting_experiment(
    n: int,
    *,
    distribution: SortDistribution = SortDistribution.UNIFORM,
    modes: Sequence[SortMode] = ALL_SORT_MODES,
    threads: int = 0,
    repetitions: int = 5,
    cpu_warmup: int = 1,
    gpu_warmup: int = 2,
    seed: int = DEFAULT_SEED,
    x: Optional[np.ndarray] = None,
    validate: bool = True,
    return_output: bool = False,
    engine: Optional[NativeEngine] = None,
) -> SortingExperiment:
    """Sorts one int32 array with each requested mode.

    Every mode receives the very same input (``x`` if given, otherwise a
    deterministic dataset from ``distribution`` and ``seed``) and is compared
    element by element with the same reference (independent NumPy sort of the
    input). CUDA modes are reported as CUDA_UNAVAILABLE (never replaced by a
    CPU run) when no device works.
    """
    if repetitions < 1:
        raise ValueError("repetitions must be >= 1")
    eng = engine or load()
    dist_label = SortDistribution(distribution).label
    if x is None:
        x = eng.sort_generate(n, distribution, seed)
    else:
        x = np.ascontiguousarray(x, dtype=np.int32)
        n = int(x.size)
        dist_label = "user"

    probe = eng.cuda_probe()
    exp = SortingExperiment(n=n, distribution=dist_label, seed=seed, repetitions=repetitions,
                            threads_requested=threads, cuda_available=probe.available,
                            cuda_message=probe.message)
    if validate:
        exp.reference = np.sort(x, kind="stable")   # independent of the native code

    for mode in modes:
        mode = SortMode(mode)
        if mode.is_cuda and not probe.available:
            exp.results.append(_sort_unavailable(mode, n, f"CUDA unavailable: {probe.message}"))
            continue
        exp.results.append(eng.sort_benchmark(
            mode, x,
            repetitions=repetitions,
            warmup_runs=gpu_warmup if mode.is_cuda else cpu_warmup,
            threads=threads,
            validate=validate,
            reference=exp.reference,
            return_output=return_output,
        ))
    return exp


# ============================================================== Monte Carlo
@dataclass
class MonteCarloExperiment:
    samples: int
    seed: int
    repetitions: int
    threads_requested: int
    cuda_available: bool
    cuda_message: str
    reference_inside: Optional[int] = None      # sequential count
    results: list[McBenchResult] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)

    def summary_rows(self) -> list[dict]:
        return metrics.summarize(self.results)

    @property
    def pi_estimate(self) -> Optional[float]:
        return None if self.reference_inside is None else 4.0 * self.reference_inside / self.samples


def _mc_unavailable(mode: McMode, samples: int, seed: int, message: str) -> McBenchResult:
    """Explicit 'not executed' result for the CUDA mode - no timings, no count."""
    return McBenchResult(
        mode=mode, status=Status.CUDA_UNAVAILABLE, message=message, samples=samples, seed=seed,
        inside=0, reference_inside=0, threads_used=0, warmup_runs=0, validated=False, valid=False,
        pi_estimate=0.0, abs_error=0.0, std_error=0.0, setup_ms=0.0, throughput_msamples=0.0,
        compute=_EMPTY, h2d=_EMPTY, d2h=_EMPTY, end_to_end=_EMPTY,
    )


def run_monte_carlo_experiment(
    samples: int,
    *,
    seed: int = DEFAULT_SEED,
    modes: Sequence[McMode] = ALL_MC_MODES,
    threads: int = 0,
    repetitions: int = 5,
    cpu_warmup: int = 1,
    gpu_warmup: int = 2,
    cuda_block_size: int = 0,
    cuda_grid_size: int = 0,
    validate: bool = True,
    engine: Optional[NativeEngine] = None,
) -> MonteCarloExperiment:
    """Estimates pi with each requested mode on the SAME logical samples
    (seed, 0..samples-1). The sequential count is computed once (untimed) and
    every mode must reproduce it exactly. CUDA is reported as CUDA_UNAVAILABLE
    (never replaced by a CPU run) when no device works."""
    if repetitions < 1:
        raise ValueError("repetitions must be >= 1")
    if samples < 1:
        raise ValueError("samples must be >= 1")
    eng = engine or load()
    probe = eng.cuda_probe()
    exp = MonteCarloExperiment(samples=samples, seed=seed, repetitions=repetitions,
                               threads_requested=threads, cuda_available=probe.available,
                               cuda_message=probe.message)
    if validate:
        exp.reference_inside = eng.mc_compute(McMode.SEQUENTIAL, samples, seed)

    for mode in modes:
        mode = McMode(mode)
        if mode.is_cuda and not probe.available:
            exp.results.append(_mc_unavailable(mode, samples, seed, f"CUDA unavailable: {probe.message}"))
            continue
        exp.results.append(eng.mc_benchmark(
            mode, samples, seed,
            repetitions=repetitions,
            warmup_runs=gpu_warmup if mode.is_cuda else cpu_warmup,
            threads=threads,
            validate=validate,
            reference_inside=exp.reference_inside,
            cuda_block_size=cuda_block_size,
            cuda_grid_size=cuda_grid_size,
        ))
    return exp


# ======================================================================= CLI
def _parse_modes(text: str, enum_cls, all_modes):
    if text == "all":
        return list(all_modes)
    by_label = {md.label: md for md in enum_cls}
    try:
        modes = [by_label[s.strip()] for s in text.split(",")]
    except KeyError as exc:
        raise SystemExit(f"unknown mode {exc}; choose from {', '.join(by_label)}")
    if enum_cls(0) not in modes:
        modes = [enum_cls(0), *modes]   # sequential is the speedup baseline
    return modes


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Sequential / OpenMP / CUDA benchmarks")
    p.add_argument("--problem", choices=("matmul", "reduction", "histogram", "sorting", "monte_carlo"),
                   default="matmul")
    p.add_argument("--threads", type=int, default=0, help="OpenMP threads (0 = default)")
    p.add_argument("--reps", type=int, default=None,
                   help="measured repetitions (default 5 for matmul and sorting, 10 otherwise)")
    p.add_argument("--warmup", type=int, default=None,
                   help="untimed warm-up runs per mode (default: 1 CPU, 2 GPU)")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--modes", default="all",
                   help="comma list of mode labels or 'all' (matmul: sequential,openmp,"
                        "cuda_global,cuda_tiled; reduction: sequential,openmp,cuda_basic,"
                        "cuda_optimized; histogram: sequential,openmp,cuda_global_atomic,"
                        "cuda_shared; sorting: sequential,openmp,cuda_radix_basic,"
                        "cuda_radix_optimized; monte_carlo: sequential,openmp,cuda)")
    g = p.add_argument_group("matmul")
    g.add_argument("--m", type=int, default=1024)
    g.add_argument("--n", type=int, default=None, help="defaults to m")
    g.add_argument("--k", type=int, default=None, help="defaults to m")
    g = p.add_argument_group("reduction / histogram / sorting")
    g.add_argument("--lengths", default=None,
                   help="comma list of array lengths, e.g. 1000,1000000,10000000 "
                        "(default: 10000000 for reduction, 10000,100000,1000000,10000000 "
                        "for histogram, 1000,10000,100000,1000000,10000000 for sorting)")
    g.add_argument("--input", choices=REDUCE_INPUTS, default="random", help="reduction input")
    g = p.add_argument_group("histogram / sorting")
    g.add_argument("--bins", default="256", help="histogram: comma list of bin counts, e.g. 16,64,256,1024")
    g.add_argument("--distribution", default="uniform",
                   help="a comma list or 'all'. histogram: uniform, normal, skewed, concentrated; "
                        "sorting: uniform, sorted, reverse, nearly_sorted, duplicates, mixed_sign")
    g.add_argument("--range", default=f"{HIST_DEFAULT_RANGE[0]},{HIST_DEFAULT_RANGE[1]}",
                   help="inclusive value range min,max (default 0,1048575)")
    g = p.add_argument_group("monte_carlo")
    g.add_argument("--samples", default="100000,1000000,10000000,100000000",
                   help="comma list of sample counts")
    g.add_argument("--cuda-block", type=int, default=0, help="CUDA threads per block (0 = 256)")
    g.add_argument("--cuda-grid", type=int, default=0, help="CUDA blocks (0 = SMs x 8)")
    args = p.parse_args(argv)

    eng = load()
    print(f"pcl_core: {eng.path}")
    print(f"OpenMP  : _OPENMP={eng.openmp_version()}, max threads={eng.openmp_max_threads()}")

    if args.problem == "matmul":
        n = args.n or args.m
        k = args.k or args.m
        modes = _parse_modes(args.modes, Mode, ALL_MODES)
        reps = args.reps or 5
        exp = run_matmul_experiment(args.m, n, k, modes=modes, threads=args.threads,
                                    repetitions=reps, seed=args.seed, engine=eng,
                                    **_warmup_kwargs(args))
        print(f"CUDA    : {'available' if exp.cuda_available else 'UNAVAILABLE'} - {exp.cuda_message}")
        print(f"\nC({args.m}x{n}) = A({args.m}x{k}) @ B({k}x{n}), seed={args.seed}, "
              f"repetitions={reps} (median)\n")
        print(metrics.format_table(exp.summary_rows()))
        return 0 if all(r.ok or r.status == Status.CUDA_UNAVAILABLE for r in exp.results) else 1

    if args.problem == "histogram":
        return _histogram_cli(args, eng)
    if args.problem == "sorting":
        return _sorting_cli(args, eng)
    if args.problem == "monte_carlo":
        return _monte_carlo_cli(args, eng)

    modes = _parse_modes(args.modes, ReduceMode, ALL_REDUCE_MODES)
    reps = args.reps or 10
    lengths = [int(s) for s in (args.lengths or "10000000").split(",") if s.strip()]
    rc = 0
    for i, length in enumerate(lengths):
        exp = run_reduction_experiment(length, modes=modes, threads=args.threads,
                                       repetitions=reps, seed=args.seed,
                                       input_kind=args.input, engine=eng, **_warmup_kwargs(args))
        if i == 0:
            print(f"CUDA    : {'available' if exp.cuda_available else 'UNAVAILABLE'} - {exp.cuda_message}")
        print(f"\nsum of n={length:,} float64 values ({args.input}, seed={args.seed}), "
              f"repetitions={reps} (median); reference sum = {exp.reference_sum!r}\n")
        print(metrics.format_table(exp.summary_rows()))
        if not all(r.ok or r.status == Status.CUDA_UNAVAILABLE for r in exp.results):
            rc = 1
    return rc


def _warmup_kwargs(args) -> dict:
    return {} if args.warmup is None else {"cpu_warmup": args.warmup, "gpu_warmup": args.warmup}


def _parse_distributions(text: str, enum_cls) -> list:
    if text == "all":
        return list(enum_cls)
    by_label = {d.label: d for d in enum_cls}
    try:
        return [by_label[s.strip()] for s in text.split(",")]
    except KeyError as exc:
        raise SystemExit(f"unknown distribution {exc}; choose from {', '.join(by_label)} or all")


def _monte_carlo_cli(args, eng: NativeEngine) -> int:
    import math
    modes = _parse_modes(args.modes, McMode, ALL_MC_MODES)
    reps = args.reps or 5
    counts = [int(v) for v in args.samples.split(",") if v.strip()]
    rc = 0
    for i, n in enumerate(counts):
        exp = run_monte_carlo_experiment(n, seed=args.seed, modes=modes, threads=args.threads,
                                         repetitions=reps, cuda_block_size=args.cuda_block,
                                         cuda_grid_size=args.cuda_grid, engine=eng,
                                         **_warmup_kwargs(args))
        if i == 0:
            print(f"CUDA    : {'available' if exp.cuda_available else 'UNAVAILABLE'} - {exp.cuda_message}")
        warm = "default" if args.warmup is None else args.warmup
        print(f"\nMonte Carlo pi: n={n:,} samples, seed={args.seed}, repetitions={reps} (median), "
              f"warm-up={warm}")
        est = exp.pi_estimate
        se = 4.0 * math.sqrt((math.pi / 4) * (1 - math.pi / 4) / n)
        print(f"  estimator (same for every mode): inside={exp.reference_inside:,}  pi~{est:.8f}  "
              f"|pi_est - pi|={abs(est - math.pi):.2e}  SE={se:.2e}  (|err|/SE={abs(est - math.pi) / se:.2f})\n")
        print(metrics.format_table(exp.summary_rows()))
        identical = all(r.inside == exp.reference_inside for r in exp.results if r.ok)
        print(f"identical inside count in every executed mode: {'yes' if identical else 'NO'}")
        if not identical or not all(r.ok or r.status == Status.CUDA_UNAVAILABLE for r in exp.results):
            rc = 1
    return rc


def _sorting_cli(args, eng: NativeEngine) -> int:
    modes = _parse_modes(args.modes, SortMode, ALL_SORT_MODES)
    reps = args.reps or 5
    lengths = [int(s) for s in (args.lengths or "1000,10000,100000,1000000,10000000").split(",")
               if s.strip()]
    dists = _parse_distributions(args.distribution, SortDistribution)
    rc = 0
    first = True
    for dist in dists:
        for length in lengths:
            exp = run_sorting_experiment(length, distribution=dist, modes=modes, threads=args.threads,
                                         repetitions=reps, seed=args.seed, engine=eng,
                                         **_warmup_kwargs(args))
            if first:
                print(f"CUDA    : {'available' if exp.cuda_available else 'UNAVAILABLE'} - "
                      f"{exp.cuda_message}")
                first = False
            warm = "default" if args.warmup is None else args.warmup
            print(f"\nsort: n={length:,} int32, distribution={dist.label}, seed={args.seed}, "
                  f"repetitions={reps} (median), warm-up={warm}\n")
            print(metrics.format_table(exp.summary_rows()))
            if not all(r.ok or r.status == Status.CUDA_UNAVAILABLE for r in exp.results):
                rc = 1
    return rc


def _histogram_cli(args, eng: NativeEngine) -> int:
    modes = _parse_modes(args.modes, HistMode, ALL_HIST_MODES)
    reps = args.reps or 10
    lengths = [int(s) for s in (args.lengths or "10000,100000,1000000,10000000").split(",") if s.strip()]
    bins_list = [int(s) for s in args.bins.split(",") if s.strip()]
    if args.distribution == "all":
        dists = list(Distribution)
    else:
        by_label = {d.label: d for d in Distribution}
        try:
            dists = [by_label[s.strip()] for s in args.distribution.split(",")]
        except KeyError as exc:
            raise SystemExit(f"unknown distribution {exc}; choose from {', '.join(by_label)} or all")
    lo, hi = (int(v) for v in args.range.split(","))

    rc = 0
    first = True
    for dist in dists:
        for bins in bins_list:
            for length in lengths:
                exp = run_histogram_experiment(length, bins, distribution=dist, value_range=(lo, hi),
                                               modes=modes, threads=args.threads, repetitions=reps,
                                               seed=args.seed, engine=eng, **_warmup_kwargs(args))
                if first:
                    print(f"CUDA    : {'available' if exp.cuda_available else 'UNAVAILABLE'} - "
                          f"{exp.cuda_message}")
                    first = False
                seq = next((r for r in exp.results if r.mode == HistMode.SEQUENTIAL and r.ok), None)
                share = f"{100 * seq.max_bin_share:.1f}%" if seq and seq.max_bin_share is not None else "-"
                print(f"\nhistogram: n={length:,}, bins={bins}, range=[{lo}, {hi}], "
                      f"distribution={dist.label}, seed={args.seed}, repetitions={reps} (median); "
                      f"fullest bin holds {share} of the input\n")
                print(metrics.format_table(exp.summary_rows()))
                if not all(r.ok or r.status == Status.CUDA_UNAVAILABLE for r in exp.results):
                    rc = 1
    return rc


if __name__ == "__main__":
    sys.exit(main())
