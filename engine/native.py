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
from ctypes import (POINTER, c_char, c_char_p, c_double, c_float, c_int32, c_int64, c_uint8, c_uint32,
                    c_uint64)
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXPECTED_API_VERSION = 6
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
    # API v6
    POPEVAL_TABLES = 10
    POPEVAL_CONSTANTS = 11
    POPEVAL_GENSPEC = 12
    POPEVAL_SPEC = 13
    POPEVAL_RESULT = 14
    TIMING_QUARTILES = 15
    FIELD_LAYOUT = 16
    BUILD_INFO = 17
    POPEVAL_MEMORY = 18


class FieldKind(IntEnum):
    """Field kinds reported by pcl_struct_field_offset (PclFieldKind)."""

    SCALAR = 0
    POINTER = 1
    ARRAY = 2
    STRUCT = 3


class PopEvalMode(IntEnum):
    """Execution modes of Workload 6 (population fitness evaluation)."""

    SEQUENTIAL = 0
    OPENMP = 1
    CUDA_BASIC = 2       # S0 baseline
    CUDA_OPTIMIZED = 3   # switchable kernel (provisional defaults until the E3 ablation)

    @property
    def label(self) -> str:
        return {0: "sequential", 1: "openmp", 2: "cuda_basic", 3: "cuda_optimized"}[int(self)]

    @property
    def is_cuda(self) -> bool:
        return self in (PopEvalMode.CUDA_BASIC, PopEvalMode.CUDA_OPTIMIZED)


class PopEvalProfile(IntEnum):
    ONPREM = 0
    CLOUD = 1


class PopEvalValueKind(IntEnum):
    REALISTIC = 0
    EXACT = 1        # integer-valued tables for bit-exact validation


class PopulationKind(IntEnum):
    UNIFORM = 0
    NEAR_CURRENT = 1   # current placement, each gene flipped with probability `param`
    SINGLE_TIER = 2    # candidate p: every gene = p mod 3


POPEVAL_TIERS = 3
POPEVAL_NUM_AGG = 11
POPEVAL_NUM_OBJ = 3
POPEVAL_NUM_CON = 10
POPEVAL_MAX_POPULATION = 65535
POPEVAL_MAX_ITEMS = 2**31 - 1
POPEVAL_MAX_CELLS = 2**31 - 1
POPEVAL_EXACT_MAX_TABLE = 786432
POPEVAL_EXACT_MAX_SIZE = 65536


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


# ------------------------------------------------- API v6: Workload 6 + ABI
class PclPopEvalTables(ctypes.Structure):
    _fields_ = [
        ("n_items", c_int64),
        ("cost", POINTER(c_double)),
        ("wlat", POINTER(c_double)),
        ("bad", POINTER(c_uint8)),
        ("size", POINTER(c_double)),
        ("lam", POINTER(c_double)),
        ("current", POINTER(c_uint8)),
    ]


class PclPopEvalConstants(ctypes.Structure):
    _fields_ = [
        ("budget", c_double),
        ("mig_budget", c_double),
        ("mu", c_double),
        ("sum_w", c_double),
        ("capacity", c_double * 3),
        ("iops_limit", c_double * 3),
    ]


class PclPopEvalGenSpec(ctypes.Structure):
    _fields_ = [
        ("n_items", c_int64),
        ("seed", c_uint64),
        ("profile", c_int32),
        ("value_kind", c_int32),
        ("budget_phi", c_double),
        ("mig_frac", c_double),
        ("reserved", c_int32 * 4),
    ]


class PclPopEvalSpec(ctypes.Structure):
    _fields_ = [
        ("population", c_int32),
        ("omp_strategy", c_int32),
        ("omp_schedule", c_int32),
        ("cuda_block_size", c_int32),
        ("grid_items", c_int32),
        ("gene_bytes", c_int32),
        ("tables", c_int32),
        ("cand_tile", c_int32),
        ("layout", c_int32),
        ("block_reduce", c_int32),
        ("final_reduce", c_int32),
        ("exact_validation", c_int32),
        ("reserved", c_int32 * 4),
    ]


class PclTimingQuartiles(ctypes.Structure):
    _fields_ = [
        ("q1_ms", c_double),
        ("q3_ms", c_double),
        ("iqr_ms", c_double),
        ("samples", c_int32),
        ("valid", c_int32),
    ]


class PclPopEvalResult(ctypes.Structure):
    _fields_ = [
        ("status", c_int32),
        ("mode", c_int32),
        ("n_items", c_int64),
        ("population", c_int32),
        ("threads_used", c_int32),
        ("block_size", c_int32),
        ("grid_size", c_int32),
        ("warmup_runs", c_int32),
        ("validated", c_int32),
        ("valid", c_int32),
        ("validated_runs", c_int32),
        ("first_failed_run", c_int32),
        ("exact", c_int32),
        ("regs_per_thread", c_int32),
        ("local_bytes", c_int32),
        ("max_error_ratio", c_double),
        ("setup_ms", c_double),
        ("table_upload_ms", c_double),
        ("h2d_bytes_per_run", c_int64),
        ("host_bytes", c_int64),
        ("device_bytes", c_int64),
        ("throughput_mitems", c_double),
        ("resolved", PclPopEvalSpec),
        ("compute", PclTimingStats),
        ("h2d", PclTimingStats),
        ("d2h", PclTimingStats),
        ("end_to_end", PclTimingStats),
        ("compute_q", PclTimingQuartiles),
        ("end_to_end_q", PclTimingQuartiles),
        ("message", c_char * MESSAGE_LEN),
    ]


class PclFieldLayout(ctypes.Structure):
    _fields_ = [
        ("struct_size", c_int64),
        ("struct_align", c_int64),
        ("field_offset", c_int64),
        ("field_size", c_int64),
        ("field_count", c_int32),
        ("field_kind", c_int32),
    ]


class PclBuildInfo(ctypes.Structure):
    _fields_ = [
        ("api_version", c_int32),
        ("openmp_version", c_int32),
        ("cuda_enabled", c_int32),
        ("cuda_arch", c_int32),
        ("msvc_full_ver", c_int32),
        ("nvcc_major", c_int32),
        ("nvcc_minor", c_int32),
        ("debug", c_int32),
        ("build_type", c_char * 64),
        ("cxx_flags", c_char * MESSAGE_LEN),
        ("cuda_flags", c_char * MESSAGE_LEN),
    ]


class PclPopEvalMemory(ctypes.Structure):
    _fields_ = [
        ("host_tables", c_int64),
        ("host_genes", c_int64),
        ("host_reference", c_int64),
        ("host_output", c_int64),
        ("host_temp", c_int64),
        ("host_total", c_int64),
        ("dev_tables", c_int64),
        ("dev_genes", c_int64),
        ("dev_partials", c_int64),
        ("dev_output", c_int64),
        ("dev_total", c_int64),
        ("host_available", c_int64),
        ("dev_available", c_int64),
        ("host_ok", c_int32),
        ("device_ok", c_int32),
    ]


# Every public struct, by PclStructId. The layout of each one is compared
# field by field with the DLL (pcl_struct_field_offset) when it is loaded.
STRUCT_CLASSES: dict[StructId, type] = {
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
    StructId.POPEVAL_TABLES: PclPopEvalTables,
    StructId.POPEVAL_CONSTANTS: PclPopEvalConstants,
    StructId.POPEVAL_GENSPEC: PclPopEvalGenSpec,
    StructId.POPEVAL_SPEC: PclPopEvalSpec,
    StructId.POPEVAL_RESULT: PclPopEvalResult,
    StructId.TIMING_QUARTILES: PclTimingQuartiles,
    StructId.FIELD_LAYOUT: PclFieldLayout,
    StructId.BUILD_INFO: PclBuildInfo,
    StructId.POPEVAL_MEMORY: PclPopEvalMemory,
}


def ctypes_field_kind(ctype) -> FieldKind:
    """FieldKind of a ctypes field type (same classification as the DLL)."""
    if issubclass(ctype, ctypes.Structure):
        return FieldKind.STRUCT
    if issubclass(ctype, ctypes.Array):
        return FieldKind.ARRAY
    if issubclass(ctype, (ctypes._Pointer, ctypes.c_void_p, ctypes.c_char_p)):
        return FieldKind.POINTER
    return FieldKind.SCALAR


def ctypes_layout(cls) -> dict:
    """Layout of a ctypes struct in the same shape as the native probe."""
    return {
        "size": ctypes.sizeof(cls),
        "align": ctypes.alignment(cls),
        "fields": [
            {"name": name, "offset": getattr(cls, name).offset, "size": getattr(cls, name).size,
             "kind": int(ctypes_field_kind(ftype))}
            for name, ftype in cls._fields_
        ],
    }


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
class TimingQuartiles:
    """First / third quartile and IQR (ms); ``valid`` only with >= 8 samples."""

    q1_ms: float
    q3_ms: float
    iqr_ms: float
    samples: int
    valid: bool

    @classmethod
    def from_c(cls, q: PclTimingQuartiles) -> "TimingQuartiles":
        return cls(q.q1_ms, q.q3_ms, q.iqr_ms, q.samples, bool(q.valid))


POPEVAL_SPEC_FIELDS = tuple(name for name, _ in PclPopEvalSpec._fields_ if name != "reserved")


def _spec_to_dict(s: PclPopEvalSpec) -> dict:
    return {name: int(getattr(s, name)) for name in POPEVAL_SPEC_FIELDS}


@dataclass
class PopEvalBenchResult:
    """Python view of ``PclPopEvalResult`` (Workload 6)."""

    mode: PopEvalMode
    status: Status
    message: str
    n_items: int
    population: int
    threads_used: int
    block_size: int
    grid_size: int
    warmup_runs: int
    validated: bool
    valid: bool
    validated_runs: int
    first_failed_run: int
    exact: bool
    regs_per_thread: int
    local_bytes: int
    max_error_ratio: float
    setup_ms: float
    table_upload_ms: float
    h2d_bytes_per_run: int
    host_bytes: int
    device_bytes: int
    throughput_mitems: float
    resolved: dict
    compute: TimingStats
    h2d: TimingStats
    d2h: TimingStats
    end_to_end: TimingStats
    compute_q: TimingQuartiles
    end_to_end_q: TimingQuartiles

    @property
    def ok(self) -> bool:
        return self.status == Status.OK

    @classmethod
    def from_c(cls, r: PclPopEvalResult) -> "PopEvalBenchResult":
        return cls(
            mode=_to_mode(PopEvalMode, r.mode), status=_to_status(r.status),
            message=r.message.decode("utf-8", errors="replace"),
            n_items=r.n_items, population=r.population, threads_used=r.threads_used,
            block_size=r.block_size, grid_size=r.grid_size, warmup_runs=r.warmup_runs,
            validated=bool(r.validated), valid=bool(r.valid), validated_runs=r.validated_runs,
            first_failed_run=r.first_failed_run, exact=bool(r.exact),
            regs_per_thread=r.regs_per_thread, local_bytes=r.local_bytes,
            max_error_ratio=r.max_error_ratio, setup_ms=r.setup_ms,
            table_upload_ms=r.table_upload_ms, h2d_bytes_per_run=r.h2d_bytes_per_run,
            host_bytes=r.host_bytes, device_bytes=r.device_bytes,
            throughput_mitems=r.throughput_mitems, resolved=_spec_to_dict(r.resolved),
            compute=TimingStats.from_c(r.compute), h2d=TimingStats.from_c(r.h2d),
            d2h=TimingStats.from_c(r.d2h), end_to_end=TimingStats.from_c(r.end_to_end),
            compute_q=TimingQuartiles.from_c(r.compute_q),
            end_to_end_q=TimingQuartiles.from_c(r.end_to_end_q),
        )


@dataclass
class PopEvalTables:
    """Workload 6 input tables (NumPy arrays owned by Python) and the
    matching derive constants. ``view()`` builds the C struct; keep this
    object alive while the view is in use."""

    cost: np.ndarray      # (N, 3) float64
    wlat: np.ndarray      # (N, 3) float64
    bad: np.ndarray       # (N, 3) uint8
    size: np.ndarray      # (N,) float64
    lam: np.ndarray       # (N,) float64
    current: np.ndarray   # (N,) uint8
    constants: dict = field(default_factory=dict)

    @property
    def n_items(self) -> int:
        return int(self.size.shape[0])

    def view(self) -> PclPopEvalTables:
        n = self.n_items
        for name, arr, shape, dtype in (("cost", self.cost, (n, 3), np.float64),
                                        ("wlat", self.wlat, (n, 3), np.float64),
                                        ("bad", self.bad, (n, 3), np.uint8),
                                        ("size", self.size, (n,), np.float64),
                                        ("lam", self.lam, (n,), np.float64),
                                        ("current", self.current, (n,), np.uint8)):
            if arr.shape != shape or arr.dtype != dtype or not arr.flags.c_contiguous:
                raise ValueError(f"tables.{name} must be a C-contiguous {np.dtype(dtype).name} "
                                 f"array of shape {shape}, got {arr.dtype} {arr.shape}")
        return PclPopEvalTables(
            n, self.cost.ctypes.data_as(POINTER(c_double)), self.wlat.ctypes.data_as(POINTER(c_double)),
            self.bad.ctypes.data_as(POINTER(c_uint8)), self.size.ctypes.data_as(POINTER(c_double)),
            self.lam.ctypes.data_as(POINTER(c_double)), self.current.ctypes.data_as(POINTER(c_uint8)))


def popeval_constants_to_c(c: dict) -> PclPopEvalConstants:
    out = PclPopEvalConstants()
    out.budget = float(c["budget"])
    out.mig_budget = float(c["mig_budget"])
    out.mu = float(c["mu"])
    out.sum_w = float(c["sum_w"])
    for k in range(3):
        out.capacity[k] = float(c["capacity"][k])
        out.iops_limit[k] = float(c["iops_limit"][k])
    return out


def popeval_constants_from_c(c: PclPopEvalConstants) -> dict:
    return {"budget": c.budget, "mig_budget": c.mig_budget, "mu": c.mu, "sum_w": c.sum_w,
            "capacity": [c.capacity[k] for k in range(3)],
            "iops_limit": [c.iops_limit[k] for k in range(3)]}


def popeval_spec(population: int = 0, **fields) -> PclPopEvalSpec:
    """PclPopEvalSpec with the given fields (all others 0 = mode default)."""
    s = PclPopEvalSpec()
    s.population = int(population)
    for name, value in fields.items():
        if name not in POPEVAL_SPEC_FIELDS:
            raise ValueError(f"unknown PclPopEvalSpec field {name!r}")
        setattr(s, name, int(value))
    return s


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


def _u8ptr(arr: np.ndarray):
    return arr.ctypes.data_as(POINTER(c_uint8))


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
        L.pcl_struct_field_offset.restype = c_int32
        L.pcl_struct_field_offset.argtypes = [c_int32, c_int32, POINTER(PclFieldLayout)]
        L.pcl_build_info.restype = c_int32
        L.pcl_build_info.argtypes = [POINTER(PclBuildInfo)]
        L.pcl_popeval_generate_tables.restype = c_int32
        L.pcl_popeval_generate_tables.argtypes = [
            POINTER(PclPopEvalGenSpec), POINTER(c_double), POINTER(c_double), POINTER(c_uint8),
            POINTER(c_double), POINTER(c_double), POINTER(c_uint8), POINTER(PclPopEvalConstants),
            POINTER(c_char), c_int32]
        L.pcl_popeval_generate_population.restype = c_int32
        L.pcl_popeval_generate_population.argtypes = [
            POINTER(PclPopEvalTables), c_int32, c_int32, c_double, c_int32, c_uint64,
            POINTER(c_uint8), POINTER(c_char), c_int32]
        L.pcl_popeval_reference.restype = c_int32
        L.pcl_popeval_reference.argtypes = [POINTER(PclPopEvalTables), POINTER(c_uint8), c_int32,
                                            POINTER(c_double), POINTER(c_char), c_int32]
        L.pcl_popeval_compute.restype = c_int32
        L.pcl_popeval_compute.argtypes = [c_int32, POINTER(PclPopEvalTables), POINTER(c_uint8),
                                          POINTER(PclPopEvalSpec), c_int32, POINTER(c_double),
                                          POINTER(c_char), c_int32]
        L.pcl_popeval_benchmark.restype = c_int32
        L.pcl_popeval_benchmark.argtypes = [c_int32, POINTER(PclPopEvalTables), POINTER(c_uint8),
                                            POINTER(PclPopEvalSpec), POINTER(PclBenchConfig),
                                            POINTER(c_double), POINTER(c_double),
                                            POINTER(PclPopEvalResult)]
        L.pcl_popeval_derive.restype = c_int32
        L.pcl_popeval_derive.argtypes = [POINTER(PclPopEvalConstants), POINTER(c_double), c_int32,
                                         POINTER(c_double), POINTER(c_double), POINTER(c_char), c_int32]
        L.pcl_popeval_memory_estimate.restype = c_int32
        L.pcl_popeval_memory_estimate.argtypes = [c_int32, c_int64, POINTER(PclPopEvalSpec), c_int32,
                                                  c_int32, POINTER(PclPopEvalMemory)]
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
        """Fails immediately unless the DLL and these bindings agree on the API
        version and on the layout of EVERY public struct: size, alignment,
        field count, and each field's offset, size and kind (size-only checks
        cannot see reordered fields)."""
        version = self._lib.pcl_api_version()
        if version != EXPECTED_API_VERSION:
            raise NativeLibraryError(
                f"pcl_core API version {version} does not match the Python bindings "
                f"({EXPECTED_API_VERSION}); rebuild the DLL or update engine/native.py"
            )
        problems = []
        for sid, ctype in STRUCT_CLASSES.items():
            problems.extend(self._layout_problems(sid, ctype))
        if problems:
            raise NativeLibraryError(
                "struct layout mismatch between pcl_core.dll and engine/native.py "
                "(rebuild the DLL or fix the ctypes definitions):\n  " + "\n  ".join(problems)
            )

    def native_layout(self, struct_id: int) -> dict:
        """Layout of a public struct as reported by the DLL (offsetof/sizeof/alignof)."""
        out = PclFieldLayout()
        st = self._lib.pcl_struct_field_offset(int(struct_id), 0, ctypes.byref(out))
        if st != Status.OK:
            raise NativeError(st, f"unknown struct id {struct_id}")
        layout = {"size": out.struct_size, "align": out.struct_align, "fields": []}
        for i in range(out.field_count):
            f = PclFieldLayout()
            st = self._lib.pcl_struct_field_offset(int(struct_id), i, ctypes.byref(f))
            if st != Status.OK:
                raise NativeError(st, f"field {i} of struct {struct_id}")
            layout["fields"].append({"offset": f.field_offset, "size": f.field_size,
                                     "kind": f.field_kind})
        return layout

    def _layout_problems(self, sid: StructId, ctype) -> list[str]:
        name = ctype.__name__
        if self._lib.pcl_struct_size(int(sid)) != ctypes.sizeof(ctype):
            return [f"{name}: DLL size {self._lib.pcl_struct_size(int(sid))} bytes, "
                    f"ctypes {ctypes.sizeof(ctype)} bytes"]
        try:
            native = self.native_layout(sid)
        except NativeError as exc:
            return [f"{name}: layout probe failed ({exc})"]
        mine = ctypes_layout(ctype)
        problems = []
        if native["align"] != mine["align"]:
            problems.append(f"{name}: DLL alignment {native['align']}, ctypes {mine['align']}")
        if len(native["fields"]) != len(mine["fields"]):
            problems.append(f"{name}: DLL has {len(native['fields'])} fields, "
                            f"ctypes {len(mine['fields'])}")
        for i, (nf, mf) in enumerate(zip(native["fields"], mine["fields"])):
            for key in ("offset", "size", "kind"):
                if nf[key] != mf[key]:
                    problems.append(f"{name}.{mf['name']} (field {i}): DLL {key} {nf[key]}, "
                                    f"ctypes {mf[key]}")
        return problems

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


    # -- build information ---------------------------------------------------
    def build_info(self) -> dict:
        """Compile-time build description (compiler, flags, CUDA architecture)."""
        b = PclBuildInfo()
        st = self._lib.pcl_build_info(ctypes.byref(b))
        if st != Status.OK:
            raise NativeError(st, "pcl_build_info failed")
        dec = lambda x: x.decode("utf-8", errors="replace")  # noqa: E731
        return {"api_version": b.api_version, "openmp_version": b.openmp_version,
                "cuda_enabled": bool(b.cuda_enabled), "cuda_arch": b.cuda_arch,
                "msvc_full_ver": b.msvc_full_ver, "nvcc_version": f"{b.nvcc_major}.{b.nvcc_minor}",
                "debug": bool(b.debug), "build_type": dec(b.build_type),
                "cxx_flags": dec(b.cxx_flags), "cuda_flags": dec(b.cuda_flags)}

    # -- Workload 6: population fitness evaluation -------------------------
    def popeval_generate_tables(self, n_items: int, seed: int = 0,
                                profile: PopEvalProfile = PopEvalProfile.ONPREM,
                                value_kind: PopEvalValueKind = PopEvalValueKind.REALISTIC,
                                budget_phi: float = 0.05, mig_frac: float = 0.02) -> PopEvalTables:
        """Deterministic tables + constants for (n_items, seed, profile, value_kind)."""
        n = int(n_items)
        if not 1 <= n <= POPEVAL_MAX_ITEMS:
            raise NativeError(Status.INVALID_ARGUMENT, f"n_items must be in [1, 2^31-1], got {n}")
        t = PopEvalTables(cost=np.empty((n, 3)), wlat=np.empty((n, 3)),
                          bad=np.empty((n, 3), dtype=np.uint8), size=np.empty(n), lam=np.empty(n),
                          current=np.empty(n, dtype=np.uint8))
        g = PclPopEvalGenSpec(n_items=n, seed=int(seed), profile=int(profile),
                              value_kind=int(value_kind), budget_phi=float(budget_phi),
                              mig_frac=float(mig_frac))
        c = PclPopEvalConstants()
        msg = ctypes.create_string_buffer(MESSAGE_LEN)
        st = self._lib.pcl_popeval_generate_tables(
            ctypes.byref(g), _dptr(t.cost), _dptr(t.wlat), _u8ptr(t.bad), _dptr(t.size),
            _dptr(t.lam), _u8ptr(t.current), ctypes.byref(c), msg, MESSAGE_LEN)
        if st != Status.OK:
            raise NativeError(st, msg.value.decode("utf-8", errors="replace"))
        t.constants = popeval_constants_from_c(c)
        return t

    def popeval_generate_population(self, tables: PopEvalTables, population: int,
                                    kind: PopulationKind = PopulationKind.UNIFORM, param: float = 0.0,
                                    invalid_per_candidate: int = 0, seed: int = 0) -> np.ndarray:
        """Deterministic (population, N) uint8 gene matrix."""
        view = tables.view()
        P = int(population)
        genes = np.empty((max(P, 0), tables.n_items), dtype=np.uint8)
        msg = ctypes.create_string_buffer(MESSAGE_LEN)
        st = self._lib.pcl_popeval_generate_population(
            ctypes.byref(view), P, int(kind), float(param), int(invalid_per_candidate), int(seed),
            _u8ptr(genes) if genes.size else None, msg, MESSAGE_LEN)
        if st != Status.OK:
            raise NativeError(st, msg.value.decode("utf-8", errors="replace"))
        return genes

    def _genes(self, tables: PopEvalTables, genes) -> np.ndarray:
        g = np.ascontiguousarray(genes, dtype=np.uint8)
        if g.ndim != 2 or g.shape[1] != tables.n_items:
            raise ValueError(f"genes must have shape (P, {tables.n_items}), got {g.shape}")
        return g

    def popeval_reference(self, tables: PopEvalTables, genes) -> np.ndarray:
        """Compensated sequential reference aggregates, shape (P, 11)."""
        g = self._genes(tables, genes)
        view = tables.view()
        out = np.empty((g.shape[0], POPEVAL_NUM_AGG))
        msg = ctypes.create_string_buffer(MESSAGE_LEN)
        st = self._lib.pcl_popeval_reference(ctypes.byref(view), _u8ptr(g) if g.size else None,
                                             g.shape[0], _dptr(out) if out.size else None,
                                             msg, MESSAGE_LEN)
        if st != Status.OK:
            raise NativeError(st, msg.value.decode("utf-8", errors="replace"))
        return out

    def popeval_derive(self, constants: dict, agg) -> tuple[np.ndarray, np.ndarray]:
        """Objectives F (P, 3) and constraints G (P, 10) from aggregates (P, 11)."""
        a = np.ascontiguousarray(agg, dtype=np.float64)
        if a.ndim != 2 or a.shape[1] != POPEVAL_NUM_AGG:
            raise ValueError(f"aggregates must have shape (P, 11), got {a.shape}")
        P = a.shape[0]
        F = np.empty((P, POPEVAL_NUM_OBJ))
        G = np.empty((P, POPEVAL_NUM_CON))
        c = popeval_constants_to_c(constants)
        msg = ctypes.create_string_buffer(MESSAGE_LEN)
        st = self._lib.pcl_popeval_derive(ctypes.byref(c), _dptr(a) if P else None, P,
                                          _dptr(F) if P else None, _dptr(G) if P else None,
                                          msg, MESSAGE_LEN)
        if st != Status.OK:
            raise NativeError(st, msg.value.decode("utf-8", errors="replace"))
        return F, G

    def popeval_compute(self, mode: PopEvalMode, tables: PopEvalTables, genes,
                        spec: Optional[PclPopEvalSpec] = None, threads: int = 0) -> np.ndarray:
        """Single untimed evaluation (P, 11). Raises NativeError on failure."""
        g = self._genes(tables, genes)
        s = spec if spec is not None else popeval_spec(g.shape[0])
        if s.population != g.shape[0]:
            raise ValueError(f"spec.population {s.population} != genes rows {g.shape[0]}")
        view = tables.view()
        out = np.empty((g.shape[0], POPEVAL_NUM_AGG))
        msg = ctypes.create_string_buffer(MESSAGE_LEN)
        st = self._lib.pcl_popeval_compute(int(mode), ctypes.byref(view), _u8ptr(g) if g.size else None,
                                           ctypes.byref(s), int(threads),
                                           _dptr(out) if out.size else None, msg, MESSAGE_LEN)
        if st != Status.OK:
            raise NativeError(st, msg.value.decode("utf-8", errors="replace"))
        return out

    def popeval_benchmark(self, mode: PopEvalMode, tables: PopEvalTables, genes,
                          spec: Optional[PclPopEvalSpec] = None, *, repetitions: int = 15,
                          warmup_runs: int = 1, threads: int = 0, validate: bool = True,
                          reference: Optional[np.ndarray] = None,
                          return_output: bool = False):
        """Benchmarks one mode. Non-OK statuses are reported in the result.
        With ``validate`` every measured run is compared with ``reference`` (or
        the native compensated reference): bit-exactly when the spec has
        ``exact_validation=1``, otherwise within the reduction error bound."""
        g = self._genes(tables, genes)
        s = spec if spec is not None else popeval_spec(g.shape[0])
        if s.population != g.shape[0]:
            raise ValueError(f"spec.population {s.population} != genes rows {g.shape[0]}")
        if reference is not None:
            reference = np.ascontiguousarray(reference, dtype=np.float64)
            if reference.shape != (g.shape[0], POPEVAL_NUM_AGG):
                raise ValueError(f"reference must have shape ({g.shape[0]}, 11)")
        out = np.empty((g.shape[0], POPEVAL_NUM_AGG)) if return_output else None
        cfg = PclBenchConfig(repetitions=int(repetitions), warmup_runs=int(warmup_runs),
                             num_threads=int(threads), validate=1 if validate else 0,
                             rel_tol=0.0, abs_tol=0.0)
        view = tables.view()
        res = PclPopEvalResult()
        self._lib.pcl_popeval_benchmark(
            int(mode), ctypes.byref(view), _u8ptr(g) if g.size else None, ctypes.byref(s),
            ctypes.byref(cfg), _dptr(reference) if reference is not None and reference.size else None,
            _dptr(out) if out is not None and out.size else None, ctypes.byref(res))
        result = PopEvalBenchResult.from_c(res)
        return (result, out) if return_output else result

    def popeval_memory_estimate(self, mode: PopEvalMode, n_items: int,
                                spec: Optional[PclPopEvalSpec] = None, threads: int = 0,
                                include_caller_buffers: bool = True) -> dict:
        """Byte counts of a benchmark call (see PclPopEvalMemory). Raises NativeError
        for invalid arguments, a size overflow, or a CUDA mode without a device."""
        s = spec if spec is not None else popeval_spec(0)
        m = PclPopEvalMemory()
        st = self._lib.pcl_popeval_memory_estimate(int(mode), c_int64(int(n_items)), ctypes.byref(s),
                                                   int(threads), 1 if include_caller_buffers else 0,
                                                   ctypes.byref(m))
        if st != Status.OK:
            raise NativeError(st, "pcl_popeval_memory_estimate failed")
        out = {name: getattr(m, name) for name, _ in PclPopEvalMemory._fields_}
        out["host_ok"] = bool(m.host_ok)
        out["device_ok"] = bool(m.device_ok)
        return out


_ENGINE: Optional[NativeEngine] = None


def load(path: Optional[os.PathLike] = None) -> NativeEngine:
    """Returns a process-wide engine instance (loaded on first use)."""
    global _ENGINE
    if _ENGINE is None or path is not None:
        _ENGINE = NativeEngine(path)
    return _ENGINE
