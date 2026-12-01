"""ctypes bindings for the native engine (pcl_core.dll).

This module mirrors the C structures declared in ``core/include/pcl_api.h``
and wraps every exported function with argument checking and conversion to
NumPy / Python types. It never fabricates results: if the DLL cannot be
loaded, or a native call fails, an exception or an explicit non-OK status is
returned to the caller.

DLL lookup order:
  1. the path given to :func:`load` / ``NativeEngine(path)``;
  2. the ``PCL_CORE_DLL`` environment variable;
  3. ``<project root>/build/bin/pcl_core.dll``.
"""
from __future__ import annotations

import ctypes
import os
import sys
from ctypes import POINTER, c_char, c_char_p, c_double, c_float, c_int32, c_int64, c_uint32, c_uint64
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXPECTED_API_VERSION = 5
MESSAGE_LEN = 256


# --------------------------------------------------------------------- enums
class Status(IntEnum):
    OK = 0
    INVALID_ARGUMENT = 1
    OUT_OF_MEMORY = 2
    OPENMP_UNAVAILABLE = 3
    CUDA_UNAVAILABLE = 4
    CUDA_RUNTIME = 5
    VALIDATION_FAILED = 6
    INTERNAL = 7


class Mode(IntEnum):
    SEQUENTIAL = 0
    OPENMP = 1
    CUDA_GLOBAL = 2
    CUDA_TILED = 3

    @property
    def label(self) -> str:
        return {0: "sequential", 1: "openmp", 2: "cuda_global", 3: "cuda_tiled"}[int(self)]

    @property
    def is_cuda(self) -> bool:
        return self in (Mode.CUDA_GLOBAL, Mode.CUDA_TILED)


class ReduceMode(IntEnum):
    """Execution modes of the sum reduction (same numeric values as Mode)."""

    SEQUENTIAL = 0
    OPENMP = 1
    CUDA_BASIC = 2       # 1 element/thread, interleaved shared-memory tree, repeated passes
    CUDA_OPTIMIZED = 3   # grid-stride + warp shuffles + shared memory, two stages

    @property
    def label(self) -> str:
        return {0: "sequential", 1: "openmp", 2: "cuda_basic", 3: "cuda_optimized"}[int(self)]

    @property
    def is_cuda(self) -> bool:
        return self in (ReduceMode.CUDA_BASIC, ReduceMode.CUDA_OPTIMIZED)


class HistMode(IntEnum):
    """Execution modes of the histogram (same numeric values as Mode)."""

    SEQUENTIAL = 0
    OPENMP = 1
    CUDA_GLOBAL_ATOMIC = 2   # one element per thread, atomicAdd on global counters
    CUDA_SHARED = 3          # per-warp shared-memory sub-histograms, block merge

    @property
    def label(self) -> str:
        return {0: "sequential", 1: "openmp", 2: "cuda_global_atomic", 3: "cuda_shared"}[int(self)]

    @property
    def is_cuda(self) -> bool:
        return self in (HistMode.CUDA_GLOBAL_ATOMIC, HistMode.CUDA_SHARED)


class Distribution(IntEnum):
    """Histogram input distributions (PclDistribution)."""

    UNIFORM = 0
    NORMAL = 1
    SKEWED = 2
    CONCENTRATED = 3

    @property
    def label(self) -> str:
        return self.name.lower()


HIST_MAX_BINS = 65536
HIST_MAX_N = 2**31 - 1
HIST_DEFAULT_RANGE = (0, 2**20 - 1)


class SortMode(IntEnum):
    """Execution modes of sorting (same numeric values as Mode)."""

    SEQUENTIAL = 0       # std::sort
    OPENMP = 1           # chunk sort + merge-path parallel merge rounds
    CUDA_RADIX_BASIC = 2       # LSD radix, 1 bit/pass (32 passes): flags + scan + split scatter
    CUDA_RADIX_OPTIMIZED = 3   # LSD radix, 4 bits/pass (8 passes): tile histograms + scan +
                               # shared-memory local sort + coalesced scatter

    @property
    def label(self) -> str:
        return {0: "sequential", 1: "openmp", 2: "cuda_radix_basic",
                3: "cuda_radix_optimized"}[int(self)]

    @property
    def is_cuda(self) -> bool:
        return self in (SortMode.CUDA_RADIX_BASIC, SortMode.CUDA_RADIX_OPTIMIZED)


class SortDistribution(IntEnum):
    """Sorting datasets (PclSortDistribution)."""

    UNIFORM = 0        # full int32 range
    SORTED = 1
    REVERSE = 2
    NEARLY_SORTED = 3  # sorted + n/100 random swaps
    DUPLICATES = 4     # 16 distinct values incl. INT32_MIN, 0, INT32_MAX
    MIXED_SIGN = 5     # uniform in [-1000000, 1000000]

    @property
    def label(self) -> str:
        return self.name.lower()


SORT_MAX_N = 2**31 - 1


class McMode(IntEnum):
    """Execution modes of Monte Carlo pi (mode 3 does not exist for this problem)."""

    SEQUENTIAL = 0
    OPENMP = 1
    CUDA = 2       # grid-stride kernel, per-block shuffle reduction, one atomic per block

    @property
    def label(self) -> str:
        return {0: "sequential", 1: "openmp", 2: "cuda"}[int(self)]

    @property
    def is_cuda(self) -> bool:
        return self == McMode.CUDA


MC_MAX_SAMPLES = 2**62


class StructId(IntEnum):
    BENCH_CONFIG = 0
    MATMUL_RESULT = 1
    DEVICE_INFO = 2
    REDUCE_RESULT = 3
    TIMING_STATS = 4
    HIST_SPEC = 5
    HIST_RESULT = 6
    SORT_RESULT = 7
    MC_SPEC = 8
    MC_RESULT = 9


# ---------------------------------------------------------------- structures
class PclTimingStats(ctypes.Structure):
    _fields_ = [
        ("median_ms", c_double),
        ("min_ms", c_double),
        ("max_ms", c_double),
        ("mean_ms", c_double),
        ("stddev_ms", c_double),
        ("samples", c_int32),
        ("reserved", c_int32),
    ]


class PclBenchConfig(ctypes.Structure):
    _fields_ = [
        ("repetitions", c_int32),
        ("warmup_runs", c_int32),
        ("num_threads", c_int32),
        ("validate", c_int32),
        ("rel_tol", c_double),
        ("abs_tol", c_double),
    ]


class PclMatmulResult(ctypes.Structure):
    _fields_ = [
        ("status", c_int32),
        ("mode", c_int32),
        ("m", c_int32),
        ("n", c_int32),
        ("k", c_int32),
        ("threads_used", c_int32),
        ("block_x", c_int32),
        ("block_y", c_int32),
        ("grid_x", c_int32),
        ("grid_y", c_int32),
        ("warmup_runs", c_int32),
        ("validated", c_int32),
        ("valid", c_int32),
        ("mismatches", c_int32),
        ("max_abs_error", c_double),
        ("max_rel_error", c_double),
        ("rel_tol_used", c_double),
        ("abs_tol_used", c_double),
        ("setup_ms", c_double),
        ("gflops", c_double),
        ("compute", PclTimingStats),
        ("h2d", PclTimingStats),
        ("d2h", PclTimingStats),
        ("end_to_end", PclTimingStats),
        ("message", c_char * MESSAGE_LEN),
    ]


class PclReduceResult(ctypes.Structure):
    _fields_ = [
        ("status", c_int32),
        ("mode", c_int32),
        ("n", c_int64),
        ("threads_used", c_int32),
        ("block_size", c_int32),
        ("grid_size", c_int32),
        ("kernel_launches", c_int32),
        ("warmup_runs", c_int32),
        ("validated", c_int32),
        ("valid", c_int32),
        ("reserved", c_int32),
        ("sum", c_double),
        ("reference_sum", c_double),
        ("abs_error", c_double),
        ("tolerance", c_double),
        ("setup_ms", c_double),
        ("throughput_gbs", c_double),
        ("compute", PclTimingStats),
        ("h2d", PclTimingStats),
        ("d2h", PclTimingStats),
        ("end_to_end", PclTimingStats),
        ("message", c_char * MESSAGE_LEN),
    ]


class PclHistSpec(ctypes.Structure):
    _fields_ = [
        ("bins", c_int32),
        ("min_value", c_int32),
        ("max_value", c_int32),
        ("reserved", c_int32),
    ]


class PclHistResult(ctypes.Structure):
    _fields_ = [
        ("status", c_int32),
        ("mode", c_int32),
        ("n", c_int64),
        ("bins", c_int32),
        ("min_value", c_int32),
        ("max_value", c_int32),
        ("threads_used", c_int32),
        ("block_size", c_int32),
        ("grid_size", c_int32),
        ("kernel_launches", c_int32),
        ("shared_mem_bytes", c_int32),
        ("replicas", c_int32),
        ("bin_windows", c_int32),
        ("warmup_runs", c_int32),
        ("validated", c_int32),
        ("valid", c_int32),
        ("mismatched_bins", c_int32),
        ("total_count", c_int64),
        ("out_of_range", c_int64),
        ("max_bin_count", c_int64),
        ("reserved64", c_int64),
        ("setup_ms", c_double),
        ("throughput_melems", c_double),
        ("compute", PclTimingStats),
        ("h2d", PclTimingStats),
        ("d2h", PclTimingStats),
        ("end_to_end", PclTimingStats),
        ("message", c_char * MESSAGE_LEN),
    ]


class PclSortResult(ctypes.Structure):
    _fields_ = [
        ("status", c_int32),
        ("mode", c_int32),
        ("n", c_int64),
        ("threads_used", c_int32),
        ("chunks", c_int32),
        ("merge_rounds", c_int32),
        ("block_size", c_int32),
        ("grid_size", c_int32),
        ("passes", c_int32),
        ("bits_per_pass", c_int32),
        ("kernel_launches", c_int32),
        ("warmup_runs", c_int32),
        ("validated", c_int32),
        ("valid", c_int32),
        ("matches_reference", c_int32),
        ("is_sorted", c_int32),
        ("is_permutation", c_int32),
        ("mismatches", c_int64),
        ("first_mismatch", c_int64),
        ("setup_ms", c_double),
        ("throughput_melems", c_double),
        ("compute", PclTimingStats),
        ("h2d", PclTimingStats),
        ("d2h", PclTimingStats),
        ("end_to_end", PclTimingStats),
        ("message", c_char * MESSAGE_LEN),
    ]


class PclMcSpec(ctypes.Structure):
    _fields_ = [
        ("samples", c_int64),
        ("seed", c_uint64),
        ("cuda_block_size", c_int32),
        ("cuda_grid_size", c_int32),
    ]


class PclMcResult(ctypes.Structure):
    _fields_ = [
        ("status", c_int32),
        ("mode", c_int32),
        ("samples", c_int64),
        ("seed", c_uint64),
        ("inside", c_int64),
        ("reference_inside", c_int64),
        ("threads_used", c_int32),
        ("block_size", c_int32),
        ("grid_size", c_int32),
        ("warmup_runs", c_int32),
        ("validated", c_int32),
        ("valid", c_int32),
        ("pi_estimate", c_double),
        ("abs_error", c_double),
        ("std_error", c_double),
        ("setup_ms", c_double),
        ("throughput_msamples", c_double),
        ("compute", PclTimingStats),
        ("h2d", PclTimingStats),
        ("d2h", PclTimingStats),
        ("end_to_end", PclTimingStats),
        ("message", c_char * MESSAGE_LEN),
    ]


class PclDeviceInfo(ctypes.Structure):
    _fields_ = [
        ("available", c_int32),
        ("device_count", c_int32),
        ("device_index", c_int32),
        ("cc_major", c_int32),
        ("cc_minor", c_int32),
        ("multiprocessors", c_int32),
        ("max_threads_per_block", c_int32),
        ("shared_mem_per_block", c_int32),
        ("runtime_version", c_int32),
        ("driver_version", c_int32),
        ("reserved", c_int32),
        ("total_mem_mb", c_double),
        ("free_mem_mb", c_double),
        ("name", c_char * MESSAGE_LEN),
        ("message", c_char * MESSAGE_LEN),
    ]


# ------------------------------------------------------------ Python results
@dataclass
class TimingStats:
    """Summary of the measured repetitions, all values in milliseconds."""

    median_ms: float
    min_ms: float
    max_ms: float
    mean_ms: float
    stddev_ms: float
    samples: int

    @classmethod
    def from_c(cls, s: PclTimingStats) -> "TimingStats":
        return cls(s.median_ms, s.min_ms, s.max_ms, s.mean_ms, s.stddev_ms, s.samples)


@dataclass
class MatmulBenchResult:
    """Python view of ``PclMatmulResult``.

    ``compute`` is the CPU computation time for CPU modes and the KERNEL-ONLY
    time for CUDA modes. ``end_to_end`` includes host<->device transfers for
    CUDA modes and equals ``compute`` for CPU modes.
    """

    mode: Mode
    status: Status
    message: str
    m: int
    n: int
    k: int
    threads_used: int
    warmup_runs: int
    validated: bool
    valid: bool
    mismatches: int
    max_abs_error: float
    max_rel_error: float
    rel_tol: float
    abs_tol: float
    setup_ms: float
    gflops: float
    compute: TimingStats
    h2d: TimingStats
    d2h: TimingStats
    end_to_end: TimingStats
    cuda_block: tuple = (0, 0)
    cuda_grid: tuple = (0, 0)

    @property
    def ok(self) -> bool:
        return self.status == Status.OK

    @classmethod
    def from_c(cls, r: PclMatmulResult) -> "MatmulBenchResult":
        return cls(
            mode=_to_mode(Mode, r.mode),
            status=_to_status(r.status),
            message=r.message.decode("utf-8", errors="replace"),
            m=r.m, n=r.n, k=r.k,
            threads_used=r.threads_used,
            warmup_runs=r.warmup_runs,
            validated=bool(r.validated),
            valid=bool(r.valid),
            mismatches=r.mismatches,
            max_abs_error=r.max_abs_error,
            max_rel_error=r.max_rel_error,
            rel_tol=r.rel_tol_used,
            abs_tol=r.abs_tol_used,
            setup_ms=r.setup_ms,
            gflops=r.gflops,
            compute=TimingStats.from_c(r.compute),
            h2d=TimingStats.from_c(r.h2d),
            d2h=TimingStats.from_c(r.d2h),
            end_to_end=TimingStats.from_c(r.end_to_end),
            cuda_block=(r.block_x, r.block_y),
            cuda_grid=(r.grid_x, r.grid_y),
        )


@dataclass
class ReduceBenchResult:
    """Python view of ``PclReduceResult`` (sum of a float64 array).

    ``compute`` is the CPU summation time for CPU modes and the time of ALL
    reduction kernel launches for CUDA modes. ``end_to_end`` additionally
    includes the input upload and the 8-byte result download for CUDA modes.
    """

    mode: ReduceMode
    status: Status
    message: str
    n: int
    threads_used: int
    warmup_runs: int
    validated: bool
    valid: bool
    sum: float
    reference_sum: float
    abs_error: float
    tolerance: float
    setup_ms: float
    throughput_gbs: float
    compute: TimingStats
    h2d: TimingStats
    d2h: TimingStats
    end_to_end: TimingStats
    block_size: int = 0
    grid_size: int = 0
    kernel_launches: int = 0

    @property
    def ok(self) -> bool:
        return self.status == Status.OK

    @classmethod
    def from_c(cls, r: PclReduceResult) -> "ReduceBenchResult":
        return cls(
            mode=_to_mode(ReduceMode, r.mode),
            status=_to_status(r.status),
            message=r.message.decode("utf-8", errors="replace"),
            n=r.n,
            threads_used=r.threads_used,
            warmup_runs=r.warmup_runs,
            validated=bool(r.validated),
            valid=bool(r.valid),
            sum=r.sum,
            reference_sum=r.reference_sum,
            abs_error=r.abs_error,
            tolerance=r.tolerance,
            setup_ms=r.setup_ms,
            throughput_gbs=r.throughput_gbs,
            compute=TimingStats.from_c(r.compute),
            h2d=TimingStats.from_c(r.h2d),
            d2h=TimingStats.from_c(r.d2h),
            end_to_end=TimingStats.from_c(r.end_to_end),
            block_size=r.block_size,
            grid_size=r.grid_size,
            kernel_launches=r.kernel_launches,
        )


@dataclass
class HistBenchResult:
    """Python view of ``PclHistResult``.

    ``compute`` is the CPU histogram time for CPU modes and, for CUDA modes,
    the counter reset + histogram kernel launch(es). ``end_to_end`` adds the
    input upload and the counter download for CUDA modes.
    """

    mode: HistMode
    status: Status
    message: str
    n: int
    bins: int
    min_value: int
    max_value: int
    threads_used: int
    warmup_runs: int
    validated: bool
    valid: bool
    mismatched_bins: int
    total_count: int
    out_of_range: int
    max_bin_count: int
    setup_ms: float
    throughput_melems: float
    compute: TimingStats
    h2d: TimingStats
    d2h: TimingStats
    end_to_end: TimingStats
    block_size: int = 0
    grid_size: int = 0
    kernel_launches: int = 0
    shared_mem_bytes: int = 0
    replicas: int = 0
    bin_windows: int = 0
    counts: Optional[np.ndarray] = None   # filled when requested

    @property
    def ok(self) -> bool:
        return self.status == Status.OK

    @property
    def max_bin_share(self) -> Optional[float]:
        """Fraction of all elements in the fullest bin (contention indicator)."""
        return self.max_bin_count / self.n if self.n > 0 and self.total_count > 0 else None

    @classmethod
    def from_c(cls, r: PclHistResult, counts: Optional[np.ndarray] = None) -> "HistBenchResult":
        return cls(
            mode=_to_mode(HistMode, r.mode),
            status=_to_status(r.status),
            message=r.message.decode("utf-8", errors="replace"),
            n=r.n, bins=r.bins, min_value=r.min_value, max_value=r.max_value,
            threads_used=r.threads_used,
            warmup_runs=r.warmup_runs,
            validated=bool(r.validated),
            valid=bool(r.valid),
            mismatched_bins=r.mismatched_bins,
            total_count=r.total_count,
            out_of_range=r.out_of_range,
            max_bin_count=r.max_bin_count,
            setup_ms=r.setup_ms,
            throughput_melems=r.throughput_melems,
            compute=TimingStats.from_c(r.compute),
            h2d=TimingStats.from_c(r.h2d),
            d2h=TimingStats.from_c(r.d2h),
            end_to_end=TimingStats.from_c(r.end_to_end),
            block_size=r.block_size,
            grid_size=r.grid_size,
            kernel_launches=r.kernel_launches,
            shared_mem_bytes=r.shared_mem_bytes,
            replicas=r.replicas,
            bin_windows=r.bin_windows,
            counts=counts,
        )


@dataclass
class SortBenchResult:
    """Python view of ``PclSortResult``.

    ``compute`` is the CPU sort time (input restored untimed before each run)
    or, for CUDA modes, all sort kernels. ``end_to_end`` adds the upload and
    download of the n keys for CUDA modes.
    """

    mode: SortMode
    status: Status
    message: str
    n: int
    threads_used: int
    warmup_runs: int
    validated: bool
    valid: bool
    matches_reference: bool
    is_sorted: bool
    is_permutation: bool
    mismatches: int
    first_mismatch: int
    setup_ms: float
    throughput_melems: float
    compute: TimingStats
    h2d: TimingStats
    d2h: TimingStats
    end_to_end: TimingStats
    chunks: int = 0
    merge_rounds: int = 0
    block_size: int = 0
    grid_size: int = 0
    passes: int = 0
    bits_per_pass: int = 0
    kernel_launches: int = 0
    output: Optional[np.ndarray] = None   # sorted keys, when requested

    @property
    def ok(self) -> bool:
        return self.status == Status.OK

    @classmethod
    def from_c(cls, r: PclSortResult, output: Optional[np.ndarray] = None) -> "SortBenchResult":
        return cls(
            mode=_to_mode(SortMode, r.mode),
            status=_to_status(r.status),
            message=r.message.decode("utf-8", errors="replace"),
            n=r.n,
            threads_used=r.threads_used,
            warmup_runs=r.warmup_runs,
            validated=bool(r.validated),
            valid=bool(r.valid),
            matches_reference=bool(r.matches_reference),
            is_sorted=bool(r.is_sorted),
            is_permutation=bool(r.is_permutation),
            mismatches=r.mismatches,
            first_mismatch=r.first_mismatch,
            setup_ms=r.setup_ms,
            throughput_melems=r.throughput_melems,
            compute=TimingStats.from_c(r.compute),
            h2d=TimingStats.from_c(r.h2d),
            d2h=TimingStats.from_c(r.d2h),
            end_to_end=TimingStats.from_c(r.end_to_end),
            chunks=r.chunks,
            merge_rounds=r.merge_rounds,
            block_size=r.block_size,
            grid_size=r.grid_size,
            passes=r.passes,
            bits_per_pass=r.bits_per_pass,
            kernel_launches=r.kernel_launches,
            output=output,
        )


@dataclass
class McBenchResult:
    """Python view of ``PclMcResult``.

    Performance: ``compute`` (CPU: whole count; CUDA: counter reset + kernel),
    ``d2h`` (8-byte count) and ``end_to_end``; there is no input upload.
    Statistics: ``pi_estimate``, ``abs_error`` and ``std_error`` describe the
    ESTIMATOR and are identical for every mode (all modes count the same
    samples) - a faster mode is never more accurate.
    """

    mode: McMode
    status: Status
    message: str
    samples: int
    seed: int
    inside: int
    reference_inside: int
    threads_used: int
    warmup_runs: int
    validated: bool
    valid: bool
    pi_estimate: float
    abs_error: float
    std_error: float
    setup_ms: float
    throughput_msamples: float
    compute: TimingStats
    h2d: TimingStats
    d2h: TimingStats
    end_to_end: TimingStats
    block_size: int = 0
    grid_size: int = 0

    @property
    def ok(self) -> bool:
        return self.status == Status.OK

    @property
    def n(self) -> int:
        return self.samples

    @property
    def throughput_melems(self) -> float:
        """Million samples per second (common name used by metrics.py)."""
        return self.throughput_msamples

    @classmethod
    def from_c(cls, r: PclMcResult) -> "McBenchResult":
        return cls(
            mode=_to_mode(McMode, r.mode),
            status=_to_status(r.status),
            message=r.message.decode("utf-8", errors="replace"),
            samples=r.samples, seed=r.seed, inside=r.inside, reference_inside=r.reference_inside,
            threads_used=r.threads_used, warmup_runs=r.warmup_runs,
            validated=bool(r.validated), valid=bool(r.valid),
            pi_estimate=r.pi_estimate, abs_error=r.abs_error, std_error=r.std_error,
            setup_ms=r.setup_ms, throughput_msamples=r.throughput_msamples,
            compute=TimingStats.from_c(r.compute), h2d=TimingStats.from_c(r.h2d),
            d2h=TimingStats.from_c(r.d2h), end_to_end=TimingStats.from_c(r.end_to_end),
            block_size=r.block_size, grid_size=r.grid_size,
        )


@dataclass
class DeviceInfo:
    available: bool
    status: Status
    message: str
    name: str = ""
    device_count: int = 0
    compute_capability: str = ""
    multiprocessors: int = 0
    max_threads_per_block: int = 0
    shared_mem_per_block: int = 0
    total_mem_mb: float = 0.0
    free_mem_mb: float = 0.0
    runtime_version: int = 0
    driver_version: int = 0
    extra: dict = field(default_factory=dict)


# ---------------------------------------------------------------- exceptions
class NativeLibraryError(RuntimeError):
    """The DLL could not be found / loaded, or is incompatible."""


class NativeError(RuntimeError):
    """A native call returned a non-OK status."""

    def __init__(self, status: int, message: str):
        self.status = _to_status(status)
        super().__init__(f"{self.status.name}: {message}")


def _to_status(code: int) -> Status:
    try:
        return Status(code)
    except ValueError:
        return Status.INTERNAL


def _to_mode(enum_cls, code: int):
    """Enum member for a valid mode; the raw int for an invalid one (e.g. the
    mode echoed back in an INVALID_ARGUMENT result), so it can still be shown."""
    try:
        return enum_cls(code)
    except ValueError:
        return int(code)


# ------------------------------------------------------------------- loading
def _candidate_paths(explicit: Optional[os.PathLike]) -> list[Path]:
    paths: list[Path] = []
    if explicit:
        paths.append(Path(explicit))
    env = os.environ.get("PCL_CORE_DLL")
    if env:
        paths.append(Path(env))
    paths.append(PROJECT_ROOT / "build" / "bin" / "pcl_core.dll")
    return paths


def _as_f32_matrix(x, rows: int, cols: int, name: str) -> np.ndarray:
    arr = np.ascontiguousarray(x, dtype=np.float32)
    if arr.shape != (rows, cols):
        raise ValueError(f"{name} must have shape ({rows}, {cols}), got {arr.shape}")
    return arr


def _fptr(arr: Optional[np.ndarray]):
    if arr is None:
        return None
    return arr.ctypes.data_as(POINTER(c_float))


def _dptr(arr: np.ndarray):
    return arr.ctypes.data_as(POINTER(c_double))


def _iptr(arr: np.ndarray):
    return arr.ctypes.data_as(POINTER(c_int32))


def _u64ptr(arr: Optional[np.ndarray]):
    if arr is None:
        return None
    return arr.ctypes.data_as(POINTER(c_uint64))


def _as_i32_vector(x) -> np.ndarray:
    """Contiguous 1-D int32 array. Values that do not fit in int32 are rejected
    rather than silently wrapped."""
    arr = np.asarray(x)
    if arr.ndim != 1:
        raise ValueError(f"histogram input must be 1-D, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError("histogram input must not be empty")
    if arr.dtype != np.int32:
        if not np.issubdtype(arr.dtype, np.integer):
            raise ValueError(f"histogram input must be integers, got {arr.dtype}")
        info = np.iinfo(np.int32)
        if arr.min() < info.min or arr.max() > info.max:
            raise ValueError("histogram input values must fit in int32")
    return np.ascontiguousarray(arr, dtype=np.int32)


def _as_sort_input(x) -> np.ndarray:
    """Contiguous 1-D int32 array (may be empty). Integer values outside
    int32 are rejected rather than silently wrapped."""
    arr = np.asarray(x)
    if arr.ndim != 1:
        raise ValueError(f"sort input must be 1-D, got shape {arr.shape}")
    if arr.size and arr.dtype != np.int32:
        if not np.issubdtype(arr.dtype, np.integer):
            raise ValueError(f"sort input must be integers, got {arr.dtype}")
        info = np.iinfo(np.int32)
        if arr.min() < info.min or arr.max() > info.max:
            raise ValueError("sort input values must fit in int32")
    return np.ascontiguousarray(arr, dtype=np.int32)


def _iptr_or_null(arr: np.ndarray):
    return _iptr(arr) if arr.size else None


def _hist_spec(bins: int, value_range) -> PclHistSpec:
    lo, hi = value_range
    return PclHistSpec(bins=int(bins), min_value=int(lo), max_value=int(hi), reserved=0)


def _as_f64_vector(x) -> np.ndarray:
    """Contiguous 1-D float64 view/copy. Rejects other shapes and empty input."""
    arr = np.ascontiguousarray(x, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"reduction input must be 1-D, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError("reduction input must not be empty")
    return arr


class NativeEngine:
    """Thin, safe wrapper around pcl_core.dll."""

    def __init__(self, path: Optional[os.PathLike] = None):
        if sys.platform != "win32":
            raise NativeLibraryError("this build of the engine targets Windows (pcl_core.dll)")
        tried = []
        lib = None
        for p in _candidate_paths(path):
            tried.append(str(p))
            if p.is_file():
                try:
                    # Default (secure) search: the DLL's own folder + System32.
                    lib = ctypes.CDLL(str(p.resolve()))
                    self.path = p.resolve()
                    break
                except OSError as exc:
                    raise NativeLibraryError(
                        f"found {p} but could not load it: {exc}. The DLL needs the MSVC "
                        "runtime (vcruntime140.dll, msvcp140.dll) and OpenMP runtime "
                        "(vcomp140.dll) from the Visual C++ Redistributable."
                    ) from exc
        if lib is None:
            raise NativeLibraryError(
                "pcl_core.dll not found. Build it with scripts\\build.cmd, or set PCL_CORE_DLL. "
                "Tried: " + "; ".join(tried)
            )
        self._lib = lib
        self._declare()
        self._check_abi()

    # -- prototypes ----------------------------------------------------------
    def _declare(self) -> None:
        L = self._lib
        L.pcl_api_version.restype = c_int32
        L.pcl_api_version.argtypes = []
        L.pcl_abi_sizes.restype = None
        L.pcl_abi_sizes.argtypes = [POINTER(c_int32)] * 3
        L.pcl_struct_size.restype = c_int32
        L.pcl_struct_size.argtypes = [c_int32]
        L.pcl_fill_uniform_f64.restype = c_int32
        L.pcl_fill_uniform_f64.argtypes = [POINTER(c_double), c_int64, c_uint64]
        L.pcl_reduce_reference.restype = c_int32
        L.pcl_reduce_reference.argtypes = [POINTER(c_double), c_int64,
                                           POINTER(c_double), POINTER(c_double)]
        L.pcl_reduce_compute.restype = c_int32
        L.pcl_reduce_compute.argtypes = [c_int32, POINTER(c_double), c_int64, c_int32,
                                         POINTER(c_double), POINTER(c_char), c_int32]
        L.pcl_hist_generate.restype = c_int32
        L.pcl_hist_generate.argtypes = [POINTER(c_int32), c_int64, c_int32, c_int32, c_int32, c_uint64]
        L.pcl_hist_compute.restype = c_int32
        L.pcl_hist_compute.argtypes = [c_int32, POINTER(c_int32), c_int64, POINTER(PclHistSpec),
                                       c_int32, POINTER(c_uint64), POINTER(c_int64),
                                       POINTER(c_char), c_int32]
        L.pcl_hist_benchmark.restype = c_int32
        L.pcl_hist_benchmark.argtypes = [c_int32, POINTER(c_int32), c_int64, POINTER(PclHistSpec),
                                         POINTER(PclBenchConfig), POINTER(c_uint64),
                                         POINTER(c_uint64), POINTER(PclHistResult)]
        L.pcl_sort_generate.restype = c_int32
        L.pcl_sort_generate.argtypes = [POINTER(c_int32), c_int64, c_int32, c_uint64]
        L.pcl_sort_compute.restype = c_int32
        L.pcl_sort_compute.argtypes = [c_int32, POINTER(c_int32), POINTER(c_int32), c_int64, c_int32,
                                       POINTER(c_char), c_int32]
        L.pcl_sort_benchmark.restype = c_int32
        L.pcl_sort_benchmark.argtypes = [c_int32, POINTER(c_int32), c_int64, POINTER(PclBenchConfig),
                                         POINTER(c_int32), POINTER(c_int32), POINTER(PclSortResult)]
        L.pcl_mc_sample.restype = c_int32
        L.pcl_mc_sample.argtypes = [c_uint64, c_int64, POINTER(c_uint32), POINTER(c_uint32),
                                    POINTER(c_int32)]
        L.pcl_mc_compute.restype = c_int32
        L.pcl_mc_compute.argtypes = [c_int32, POINTER(PclMcSpec), c_int32, POINTER(c_int64),
                                     POINTER(c_char), c_int32]
        L.pcl_mc_benchmark.restype = c_int32
        L.pcl_mc_benchmark.argtypes = [c_int32, POINTER(PclMcSpec), POINTER(PclBenchConfig),
                                       POINTER(c_int64), POINTER(PclMcResult)]
        L.pcl_reduce_benchmark.restype = c_int32
        L.pcl_reduce_benchmark.argtypes = [c_int32, POINTER(c_double), c_int64,
                                           POINTER(PclBenchConfig), POINTER(c_double),
                                           POINTER(PclReduceResult)]
        L.pcl_status_string.restype = c_char_p
        L.pcl_status_string.argtypes = [c_int32]
        L.pcl_mode_string.restype = c_char_p
        L.pcl_mode_string.argtypes = [c_int32]
        L.pcl_openmp_version.restype = c_int32
        L.pcl_openmp_version.argtypes = []
        L.pcl_openmp_max_threads.restype = c_int32
        L.pcl_openmp_max_threads.argtypes = []
        L.pcl_cuda_probe.restype = c_int32
        L.pcl_cuda_probe.argtypes = [POINTER(PclDeviceInfo)]
        L.pcl_fill_uniform.restype = c_int32
        L.pcl_fill_uniform.argtypes = [POINTER(c_float), c_int64, c_uint64]
        L.pcl_matmul_compute.restype = c_int32
        L.pcl_matmul_compute.argtypes = [
            c_int32, POINTER(c_float), POINTER(c_float), POINTER(c_float),
            c_int32, c_int32, c_int32, c_int32, POINTER(c_char), c_int32,
        ]
        L.pcl_matmul_benchmark.restype = c_int32
        L.pcl_matmul_benchmark.argtypes = [
            c_int32, POINTER(c_float), POINTER(c_float), POINTER(c_float),
            c_int32, c_int32, c_int32,
            POINTER(PclBenchConfig), POINTER(c_float), POINTER(PclMatmulResult),
        ]

    def _check_abi(self) -> None:
        version = self._lib.pcl_api_version()
        if version != EXPECTED_API_VERSION:
            raise NativeLibraryError(
                f"pcl_core API version {version} does not match the Python bindings "
                f"({EXPECTED_API_VERSION}); rebuild the DLL or update engine/native.py"
            )
        structs = {
            StructId.BENCH_CONFIG: PclBenchConfig,
            StructId.MATMUL_RESULT: PclMatmulResult,
            StructId.DEVICE_INFO: PclDeviceInfo,
            StructId.REDUCE_RESULT: PclReduceResult,
            StructId.TIMING_STATS: PclTimingStats,
            StructId.HIST_SPEC: PclHistSpec,
            StructId.HIST_RESULT: PclHistResult,
            StructId.SORT_RESULT: PclSortResult,
            StructId.MC_SPEC: PclMcSpec,
            StructId.MC_RESULT: PclMcResult,
        }
        for sid, ctype in structs.items():
            native_size = self._lib.pcl_struct_size(int(sid))
            if native_size != ctypes.sizeof(ctype):
                raise NativeLibraryError(
                    f"struct layout mismatch for {ctype.__name__}: DLL {native_size} bytes, "
                    f"ctypes {ctypes.sizeof(ctype)} bytes"
                )

    # -- environment ---------------------------------------------------------
    def api_version(self) -> int:
        return int(self._lib.pcl_api_version())

    def openmp_version(self) -> int:
        """``_OPENMP`` date macro of the build (e.g. 200203 = OpenMP 2.0), 0 if absent."""
        return int(self._lib.pcl_openmp_version())

    def openmp_max_threads(self) -> int:
        return int(self._lib.pcl_openmp_max_threads())

    def cuda_probe(self) -> DeviceInfo:
        """Queries device 0 and runs a verification kernel on it."""
        info = PclDeviceInfo()
        st = _to_status(self._lib.pcl_cuda_probe(ctypes.byref(info)))
        return DeviceInfo(
            available=bool(info.available) and st == Status.OK,
            status=st,
            message=info.message.decode("utf-8", errors="replace"),
            name=info.name.decode("utf-8", errors="replace"),
            device_count=info.device_count,
            compute_capability=f"{info.cc_major}.{info.cc_minor}" if info.cc_major else "",
            multiprocessors=info.multiprocessors,
            max_threads_per_block=info.max_threads_per_block,
            shared_mem_per_block=info.shared_mem_per_block,
            total_mem_mb=info.total_mem_mb,
            free_mem_mb=info.free_mem_mb,
            runtime_version=info.runtime_version,
            driver_version=info.driver_version,
        )

    # -- inputs --------------------------------------------------------------
    def fill_uniform(self, shape, seed: int) -> np.ndarray:
        """Deterministic float32 array in [-1, 1); identical to the C++ generator."""
        out = np.empty(shape, dtype=np.float32)
        st = self._lib.pcl_fill_uniform(_fptr(out), c_int64(out.size), c_uint64(seed))
        if st != Status.OK:
            raise NativeError(st, "pcl_fill_uniform failed")
        return out

    # -- matrix multiplication ----------------------------------------------
    def matmul_compute(self, mode: Mode, a, b, threads: int = 0) -> np.ndarray:
        """Single untimed execution of C = A @ B. Raises NativeError on failure."""
        a = np.ascontiguousarray(a, dtype=np.float32)
        b = np.ascontiguousarray(b, dtype=np.float32)
        if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
            raise ValueError(f"incompatible shapes {a.shape} @ {b.shape}")
        m, k = a.shape
        n = b.shape[1]
        c = np.empty((m, n), dtype=np.float32)
        msg = ctypes.create_string_buffer(MESSAGE_LEN)
        st = self._lib.pcl_matmul_compute(int(mode), _fptr(a), _fptr(b), _fptr(c),
                                          m, n, k, int(threads), msg, MESSAGE_LEN)
        if st != Status.OK:
            raise NativeError(st, msg.value.decode("utf-8", errors="replace"))
        return c

    def matmul_benchmark(
        self,
        mode: Mode,
        a,
        b,
        *,
        repetitions: int = 5,
        warmup_runs: int = 1,
        threads: int = 0,
        validate: bool = True,
        reference: Optional[np.ndarray] = None,
        rel_tol: float = 0.0,
        abs_tol: float = 0.0,
        return_output: bool = False,
    ):
        """Benchmarks one mode. Returns a :class:`MatmulBenchResult`
        (and the output matrix if ``return_output``). Non-OK statuses are
        reported in the result, not raised, so callers can show them."""
        a = np.ascontiguousarray(a, dtype=np.float32)
        b = np.ascontiguousarray(b, dtype=np.float32)
        if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
            raise ValueError(f"incompatible shapes {a.shape} @ {b.shape}")
        m, k = a.shape
        n = b.shape[1]
        if reference is not None:
            reference = _as_f32_matrix(reference, m, n, "reference")
        c = np.empty((m, n), dtype=np.float32) if return_output else None

        cfg = PclBenchConfig(
            repetitions=int(repetitions),
            warmup_runs=int(warmup_runs),
            num_threads=int(threads),
            validate=1 if validate else 0,
            rel_tol=float(rel_tol),
            abs_tol=float(abs_tol),
        )
        res = PclMatmulResult()
        self._lib.pcl_matmul_benchmark(int(mode), _fptr(a), _fptr(b), _fptr(c), m, n, k,
                                       ctypes.byref(cfg), _fptr(reference), ctypes.byref(res))
        result = MatmulBenchResult.from_c(res)
        return (result, c) if return_output else result

    # -- sum reduction ------------------------------------------------------
    def fill_uniform_f64(self, n: int, seed: int) -> np.ndarray:
        """Deterministic float64 vector in [-1, 1). Values are identical to
        :meth:`fill_uniform` (float32 values widened exactly to float64)."""
        if n < 0:
            raise ValueError("n must be >= 0")
        out = np.empty(int(n), dtype=np.float64)
        st = self._lib.pcl_fill_uniform_f64(_dptr(out), c_int64(out.size), c_uint64(seed))
        if st != Status.OK:
            raise NativeError(st, "pcl_fill_uniform_f64 failed")
        return out

    def reduce_reference(self, x) -> tuple[float, float]:
        """Compensated (Neumaier) reference sum. Returns ``(sum, sum_abs)``."""
        x = _as_f64_vector(x)
        s, sa = c_double(), c_double()
        st = self._lib.pcl_reduce_reference(_dptr(x), c_int64(x.size), ctypes.byref(s),
                                            ctypes.byref(sa))
        if st != Status.OK:
            raise NativeError(st, "pcl_reduce_reference failed")
        return s.value, sa.value

    def reduce_compute(self, mode: ReduceMode, x, threads: int = 0) -> float:
        """Single untimed sum. Raises NativeError on failure (including
        CUDA_UNAVAILABLE - there is never a silent CPU fallback)."""
        x = _as_f64_vector(x)
        out = c_double()
        msg = ctypes.create_string_buffer(MESSAGE_LEN)
        st = self._lib.pcl_reduce_compute(int(mode), _dptr(x), c_int64(x.size), int(threads),
                                          ctypes.byref(out), msg, MESSAGE_LEN)
        if st != Status.OK:
            raise NativeError(st, msg.value.decode("utf-8", errors="replace"))
        return out.value

    def reduce_benchmark(
        self,
        mode: ReduceMode,
        x,
        *,
        repetitions: int = 5,
        warmup_runs: int = 1,
        threads: int = 0,
        validate: bool = True,
        reference: Optional[float] = None,
        abs_tol: float = 0.0,
    ) -> ReduceBenchResult:
        """Benchmarks one reduction mode. Non-OK statuses are reported in the
        result (not raised) so callers can display them."""
        x = _as_f64_vector(x)
        cfg = PclBenchConfig(
            repetitions=int(repetitions),
            warmup_runs=int(warmup_runs),
            num_threads=int(threads),
            validate=1 if validate else 0,
            rel_tol=0.0,
            abs_tol=float(abs_tol),
        )
        ref = None if reference is None else ctypes.byref(c_double(float(reference)))
        res = PclReduceResult()
        self._lib.pcl_reduce_benchmark(int(mode), _dptr(x), c_int64(x.size), ctypes.byref(cfg),
                                       ref, ctypes.byref(res))
        return ReduceBenchResult.from_c(res)

    # -- Monte Carlo pi ------------------------------------------------------
    def mc_sample(self, seed: int, index: int) -> tuple[int, int, bool]:
        """The generator itself: ``(x, y, inside)`` of sample ``index``."""
        x, y, inside = c_uint32(), c_uint32(), c_int32()
        st = self._lib.pcl_mc_sample(c_uint64(seed), c_int64(index), ctypes.byref(x),
                                     ctypes.byref(y), ctypes.byref(inside))
        if st != Status.OK:
            raise NativeError(st, f"pcl_mc_sample rejected index {index}")
        return x.value, y.value, bool(inside.value)

    def mc_compute(self, mode: McMode, samples: int, seed: int = 0, threads: int = 0,
                   cuda_block_size: int = 0, cuda_grid_size: int = 0) -> int:
        """Single untimed count of points inside the quarter disc. Raises
        NativeError on failure, including CUDA_UNAVAILABLE (no CPU fallback)."""
        spec = PclMcSpec(samples=int(samples), seed=c_uint64(seed).value,
                         cuda_block_size=int(cuda_block_size), cuda_grid_size=int(cuda_grid_size))
        inside = c_int64()
        msg = ctypes.create_string_buffer(MESSAGE_LEN)
        st = self._lib.pcl_mc_compute(int(mode), ctypes.byref(spec), int(threads), ctypes.byref(inside),
                                      msg, MESSAGE_LEN)
        if st != Status.OK:
            raise NativeError(st, msg.value.decode("utf-8", errors="replace"))
        return inside.value

    def mc_benchmark(
        self,
        mode: McMode,
        samples: int,
        seed: int = 0,
        *,
        repetitions: int = 5,
        warmup_runs: int = 1,
        threads: int = 0,
        validate: bool = True,
        reference_inside: Optional[int] = None,
        cuda_block_size: int = 0,
        cuda_grid_size: int = 0,
    ) -> McBenchResult:
        """Benchmarks one Monte Carlo mode. Non-OK statuses are reported in
        the result (not raised)."""
        spec = PclMcSpec(samples=int(samples), seed=c_uint64(seed).value,
                         cuda_block_size=int(cuda_block_size), cuda_grid_size=int(cuda_grid_size))
        cfg = PclBenchConfig(repetitions=int(repetitions), warmup_runs=int(warmup_runs),
                             num_threads=int(threads), validate=1 if validate else 0,
                             rel_tol=0.0, abs_tol=0.0)
        ref = None if reference_inside is None else ctypes.byref(c_int64(int(reference_inside)))
        res = PclMcResult()
        self._lib.pcl_mc_benchmark(int(mode), ctypes.byref(spec), ctypes.byref(cfg), ref,
                                   ctypes.byref(res))
        return McBenchResult.from_c(res)

    # -- sorting -------------------------------------------------------------
    def sort_generate(self, n: int, distribution: SortDistribution = SortDistribution.UNIFORM,
                      seed: int = 0) -> np.ndarray:
        """Deterministic int32 dataset following ``distribution``."""
        if n < 0:
            raise ValueError("n must be >= 0")
        out = np.empty(int(n), dtype=np.int32)
        st = self._lib.pcl_sort_generate(_iptr_or_null(out), c_int64(out.size), int(distribution),
                                         c_uint64(seed))
        if st != Status.OK:
            raise NativeError(st, f"pcl_sort_generate failed (distribution={int(distribution)})")
        return out

    def sort_compute(self, mode: SortMode, x, threads: int = 0) -> np.ndarray:
        """Single untimed sort; returns a new sorted int32 array (``x`` is not
        modified). Raises NativeError on failure, including CUDA_UNAVAILABLE."""
        x = _as_sort_input(x)
        out = np.empty_like(x)
        msg = ctypes.create_string_buffer(MESSAGE_LEN)
        st = self._lib.pcl_sort_compute(int(mode), _iptr_or_null(x), _iptr_or_null(out),
                                        c_int64(x.size), int(threads), msg, MESSAGE_LEN)
        if st != Status.OK:
            raise NativeError(st, msg.value.decode("utf-8", errors="replace"))
        return out

    def sort_benchmark(
        self,
        mode: SortMode,
        x,
        *,
        repetitions: int = 5,
        warmup_runs: int = 1,
        threads: int = 0,
        validate: bool = True,
        reference: Optional[np.ndarray] = None,
        return_output: bool = False,
    ) -> SortBenchResult:
        """Benchmarks one sorting mode. ``x`` is never modified. Non-OK
        statuses are reported in the result (not raised)."""
        x = _as_sort_input(x)
        if reference is not None:
            reference = np.ascontiguousarray(reference, dtype=np.int32)
            if reference.shape != x.shape:
                raise ValueError(f"reference must have shape {x.shape}, got {reference.shape}")
        out = np.empty_like(x) if return_output else None
        cfg = PclBenchConfig(repetitions=int(repetitions), warmup_runs=int(warmup_runs),
                             num_threads=int(threads), validate=1 if validate else 0,
                             rel_tol=0.0, abs_tol=0.0)
        res = PclSortResult()
        self._lib.pcl_sort_benchmark(
            int(mode), _iptr_or_null(x), c_int64(x.size), ctypes.byref(cfg),
            None if reference is None else _iptr_or_null(reference),
            None if out is None else _iptr_or_null(out), ctypes.byref(res))
        return SortBenchResult.from_c(res, out)

    # -- histogram -----------------------------------------------------------
    def hist_generate(self, n: int, distribution: Distribution = Distribution.UNIFORM,
                      value_range=HIST_DEFAULT_RANGE, seed: int = 0) -> np.ndarray:
        """Deterministic int32 input in [min, max] (inclusive) drawn from
        ``distribution``. Value i depends only on (seed, i)."""
        if n < 0:
            raise ValueError("n must be >= 0")
        lo, hi = value_range
        out = np.empty(int(n), dtype=np.int32)
        st = self._lib.pcl_hist_generate(_iptr(out), c_int64(out.size), int(distribution),
                                         int(lo), int(hi), c_uint64(seed))
        if st != Status.OK:
            raise NativeError(st, f"pcl_hist_generate failed (distribution={int(distribution)}, "
                                  f"range={value_range})")
        return out

    def hist_compute(self, mode: HistMode, x, bins: int, value_range=HIST_DEFAULT_RANGE,
                     threads: int = 0) -> tuple[np.ndarray, int]:
        """Single untimed histogram. Returns ``(counts[uint64, bins], out_of_range)``.
        Raises NativeError on failure, including CUDA_UNAVAILABLE (no CPU fallback)."""
        x = _as_i32_vector(x)
        spec = _hist_spec(bins, value_range)
        counts = np.zeros(max(int(bins), 1), dtype=np.uint64)
        oor = c_int64()
        msg = ctypes.create_string_buffer(MESSAGE_LEN)
        st = self._lib.pcl_hist_compute(int(mode), _iptr(x), c_int64(x.size), ctypes.byref(spec),
                                        int(threads), _u64ptr(counts), ctypes.byref(oor),
                                        msg, MESSAGE_LEN)
        if st != Status.OK:
            raise NativeError(st, msg.value.decode("utf-8", errors="replace"))
        return counts, oor.value

    def hist_benchmark(
        self,
        mode: HistMode,
        x,
        bins: int,
        value_range=HIST_DEFAULT_RANGE,
        *,
        repetitions: int = 5,
        warmup_runs: int = 1,
        threads: int = 0,
        validate: bool = True,
        reference: Optional[np.ndarray] = None,
        return_counts: bool = False,
    ) -> HistBenchResult:
        """Benchmarks one histogram mode. Non-OK statuses are reported in the
        result (not raised). Every bin is compared exactly with ``reference``
        (or with the sequential histogram when no reference is given)."""
        x = _as_i32_vector(x)
        spec = _hist_spec(bins, value_range)
        if reference is not None:
            reference = np.ascontiguousarray(reference, dtype=np.uint64)
            if reference.shape != (int(bins),):
                raise ValueError(f"reference must have shape ({bins},), got {reference.shape}")
        counts = np.zeros(int(bins), dtype=np.uint64) if return_counts and bins > 0 else None
        cfg = PclBenchConfig(repetitions=int(repetitions), warmup_runs=int(warmup_runs),
                             num_threads=int(threads), validate=1 if validate else 0,
                             rel_tol=0.0, abs_tol=0.0)
        res = PclHistResult()
        self._lib.pcl_hist_benchmark(int(mode), _iptr(x), c_int64(x.size), ctypes.byref(spec),
                                     ctypes.byref(cfg), _u64ptr(reference), _u64ptr(counts),
                                     ctypes.byref(res))
        return HistBenchResult.from_c(res, counts)


_ENGINE: Optional[NativeEngine] = None


def load(path: Optional[os.PathLike] = None) -> NativeEngine:
    """Returns a process-wide engine instance (loaded on first use)."""
    global _ENGINE
    if _ENGINE is None or path is not None:
        _ENGINE = NativeEngine(path)
    return _ENGINE
