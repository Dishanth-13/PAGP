"""Python-side tests of the native sum reduction (Phase 2).

Complements core/tools/selftest_reduction.cpp: exercises the ctypes bindings,
uses Python's math.fsum (exactly rounded sum) as an independent reference,
and checks the CUDA-unavailable path in a subprocess with the GPU hidden.

Run:  python -m pytest tests -v
"""
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from engine import metrics
from engine.native import NativeError, ReduceMode, Status, load
from engine.runner import make_reduction_input, run_reduction_experiment

ROOT = Path(__file__).resolve().parent.parent
SEED = 4242
ALL = list(ReduceMode)


@pytest.fixture(scope="module")
def eng():
    return load()


@pytest.fixture(scope="module")
def cuda_available(eng):
    return eng.cuda_probe().available


def _modes(cuda_available):
    return ALL if cuda_available else [ReduceMode.SEQUENTIAL, ReduceMode.OPENMP]


def _bound(x: np.ndarray) -> float:
    """Same documented tolerance as validation.cpp: (gamma_{n-1} + 2u + n u^2) * sum|x|."""
    n = x.size
    if n <= 1:
        return 0.0
    u = 2.0 ** -53
    gamma = (n - 1) * u / (1 - (n - 1) * u)
    return (gamma + 2 * u + n * u * u) * float(np.abs(x).sum())


# ----------------------------------------------------------------- inputs
def test_f64_generator_matches_f32_generator(eng):
    x64 = eng.fill_uniform_f64(1000, SEED)
    x32 = eng.fill_uniform((1000,), SEED)
    assert np.array_equal(x64, x32.astype(np.float64))
    assert np.array_equal(x64, eng.fill_uniform_f64(1000, SEED))      # deterministic
    assert not np.array_equal(x64, eng.fill_uniform_f64(1000, SEED + 1))


def test_reference_matches_fsum(eng):
    rng = np.random.default_rng(1)
    x = rng.standard_normal(100_003) * 10.0 ** rng.integers(-8, 8, 100_003)
    ref, ref_abs = eng.reduce_reference(x)
    exact = math.fsum(x)                     # correctly rounded sum
    u = 2.0 ** -53
    neumaier_bound = 2 * u * abs(exact) + x.size * u * u * float(np.abs(x).sum())
    assert abs(ref - exact) <= neumaier_bound
    assert ref_abs == pytest.approx(float(np.abs(x).sum()), rel=1e-12)


# ------------------------------------------------------------ correctness
@pytest.mark.parametrize("n", [1, 2, 7, 100, 1000, 10_000, 100_000, 1_000_000, 10_000_000,
                               255, 257, 65_537, 1_000_003])
def test_all_modes_random(eng, cuda_available, n):
    x = eng.fill_uniform_f64(n, SEED)
    exact = math.fsum(x)
    for mode in _modes(cuda_available):
        s = eng.reduce_compute(mode, x, threads=4)
        assert abs(s - exact) <= _bound(x), mode.label
        # Generator values are multiples of 2^-23 and sum|x| < 2^30, so every
        # summation order is exact here:
        assert s == exact, mode.label


@pytest.mark.parametrize("kind", ["zeros", "ones", "alternating"])
def test_all_modes_special_inputs(eng, cuda_available, kind):
    x = make_reduction_input(500_001, kind, SEED, eng)
    exact = math.fsum(x)
    for mode in _modes(cuda_available):
        assert eng.reduce_compute(mode, x) == exact, (kind, mode.label)


def test_order_dependent_rounding_within_tolerance(eng, cuda_available):
    """0.1 is not representable: different summation orders round
    differently, but every mode must stay inside the documented bound."""
    x = np.full(1_000_000, 0.1)
    exact = math.fsum(x)
    sums = {}
    for mode in _modes(cuda_available):
        r = eng.reduce_benchmark(mode, x, repetitions=1)
        assert r.ok and r.valid, (mode.label, r.message)
        assert abs(r.sum - exact) <= _bound(x)
        assert r.tolerance == pytest.approx(_bound(x), rel=1e-12)
        sums[mode.label] = r.sum
    if cuda_available:   # basic and optimized agree within tolerance
        assert abs(sums["cuda_basic"] - sums["cuda_optimized"]) <= 2 * _bound(x)


def test_mixed_magnitudes(eng, cuda_available):
    rng = np.random.default_rng(7)
    x = rng.uniform(-1, 1, 400_001) * np.where(np.arange(400_001) % 2 == 0, 1e8, 1e-8)
    exact = math.fsum(x)
    for mode in _modes(cuda_available):
        assert abs(eng.reduce_compute(mode, x) - exact) <= _bound(x), mode.label


@pytest.mark.parametrize("threads", [1, 2, 3, 5, 8, 16])
def test_openmp_thread_counts(eng, threads):
    x = eng.fill_uniform_f64(1_000_003, SEED)
    r = eng.reduce_benchmark(ReduceMode.OPENMP, x, repetitions=2, threads=threads)
    assert r.ok and r.valid
    assert r.threads_used == threads
    assert r.sum == math.fsum(x)


# ---------------------------------------------------------------- timings
def test_cpu_timing_fields(eng):
    x = eng.fill_uniform_f64(100_000, SEED)
    r = eng.reduce_benchmark(ReduceMode.SEQUENTIAL, x, repetitions=4, warmup_runs=1)
    assert r.ok and r.threads_used == 1
    assert r.compute.samples == 4 and r.warmup_runs == 1
    assert r.compute.min_ms <= r.compute.median_ms <= r.compute.max_ms
    assert r.end_to_end.median_ms == r.compute.median_ms
    assert r.h2d.samples == 0 and r.d2h.samples == 0
    assert r.kernel_launches == 0 and r.throughput_gbs > 0


@pytest.mark.parametrize("mode,n,launches", [
    (ReduceMode.CUDA_BASIC, 10_000_000, 3),      # 10^7 -> 39063 -> 153 -> 1
    (ReduceMode.CUDA_BASIC, 65_537, 3),          # 65537 -> 257 -> 2 -> 1
    (ReduceMode.CUDA_BASIC, 256, 1),
    (ReduceMode.CUDA_OPTIMIZED, 10_000_000, 2),  # grid-stride stage + 1-block stage
    (ReduceMode.CUDA_OPTIMIZED, 100, 1),         # one block suffices
])
def test_cuda_timing_fields_and_launches(eng, cuda_available, mode, n, launches):
    if not cuda_available:
        pytest.skip("CUDA unavailable")
    x = eng.fill_uniform_f64(n, SEED)
    r = eng.reduce_benchmark(mode, x, repetitions=3, warmup_runs=2)
    assert r.ok and r.valid, r.message
    assert r.kernel_launches == launches
    assert r.block_size == 256 and r.grid_size >= 1
    for stats in (r.compute, r.h2d, r.d2h, r.end_to_end):
        assert stats.samples == 3
        assert stats.median_ms > 0
    # end-to-end brackets H2D + kernels + D2H on the same stream
    assert r.end_to_end.median_ms >= r.compute.median_ms
    assert r.end_to_end.median_ms >= r.h2d.median_ms
    assert r.threads_used == 0
    assert r.sum == math.fsum(x)   # value really copied back from the device


def test_optimized_grid_is_bounded(eng, cuda_available):
    if not cuda_available:
        pytest.skip("CUDA unavailable")
    info = eng.cuda_probe()
    x = eng.fill_uniform_f64(10_000_000, SEED)
    r = eng.reduce_benchmark(ReduceMode.CUDA_OPTIMIZED, x, repetitions=1)
    assert r.grid_size == info.multiprocessors * 8   # SMs * 8 blocks, grid-stride loop
    b = eng.reduce_benchmark(ReduceMode.CUDA_BASIC, x, repetitions=1)
    assert b.grid_size == math.ceil(10_000_000 / 256)  # one element per thread


# ----------------------------------------------------------------- errors
def test_invalid_inputs(eng):
    x = eng.fill_uniform_f64(100, SEED)
    with pytest.raises(ValueError):
        eng.reduce_compute(ReduceMode.SEQUENTIAL, np.zeros((3, 3)))   # not 1-D
    with pytest.raises(ValueError):
        eng.reduce_compute(ReduceMode.SEQUENTIAL, np.array([]))       # empty
    with pytest.raises(NativeError) as exc:
        eng.reduce_compute(7, x)                                      # unsupported mode
    assert exc.value.status == Status.INVALID_ARGUMENT
    assert eng.reduce_benchmark(42, x).status == Status.INVALID_ARGUMENT
    assert eng.reduce_benchmark(ReduceMode.OPENMP, x, repetitions=0).status == Status.INVALID_ARGUMENT
    assert eng.reduce_benchmark(ReduceMode.OPENMP, x, warmup_runs=-1).status == Status.INVALID_ARGUMENT


def test_null_pointers_rejected_natively(eng):
    import ctypes
    lib = eng._lib
    assert lib.pcl_reduce_reference(None, 10, None, None) == Status.INVALID_ARGUMENT
    out = ctypes.c_double()
    assert lib.pcl_reduce_compute(0, None, 10, 0, ctypes.byref(out), None, 0) == Status.INVALID_ARGUMENT
    x = eng.fill_uniform_f64(10, SEED)
    from engine.native import _dptr
    assert lib.pcl_reduce_compute(0, _dptr(x), 10, 0, None, None, 0) == Status.INVALID_ARGUMENT
    assert lib.pcl_reduce_compute(0, _dptr(x), 0, 0, ctypes.byref(out), None, 0) == Status.INVALID_ARGUMENT


def test_incorrect_result_detected(eng, cuda_available):
    x = eng.fill_uniform_f64(10_000, SEED)
    wrong = math.fsum(x) + 1e-6
    for mode in _modes(cuda_available):
        r = eng.reduce_benchmark(mode, x, repetitions=1, reference=wrong)
        assert r.status == Status.VALIDATION_FAILED, mode.label
        assert r.validated and not r.valid
        assert r.compute.samples == 1           # timings are still reported


# -------------------------------------------------------- runner / metrics
def test_runner_and_metrics(eng, cuda_available):
    exp = run_reduction_experiment(1_000_000, threads=4, repetitions=3, engine=eng)
    rows = {r["mode"]: r for r in exp.summary_rows()}
    assert set(rows) == {"sequential", "openmp", "cuda_basic", "cuda_optimized"}
    assert rows["sequential"]["speedup"] == pytest.approx(1.0)
    assert rows["openmp"]["efficiency"] == pytest.approx(rows["openmp"]["speedup"] / 4)
    assert rows["openmp"]["threads"] == 4
    for label in ("cuda_basic", "cuda_optimized"):
        row = rows[label]
        if cuda_available:
            assert row["status"] == "OK" and row["valid"]
            assert row["efficiency"] is None   # never invented for GPUs
            # default speedup uses END-TO-END time, kernel speedup is separate
            seq = rows["sequential"]["compute_median_ms"]
            assert row["speedup"] == pytest.approx(seq / row["end_to_end_ms"])
            assert row["kernel_speedup"] == pytest.approx(seq / row["compute_median_ms"])
        else:
            assert row["status"] == "CUDA_UNAVAILABLE" and row["speedup"] is None
    table = metrics.format_table(exp.summary_rows())
    assert "GB/s" in table


def test_runner_uses_identical_input_for_all_modes(eng, cuda_available):
    x = make_reduction_input(123_457, "random", 99, eng)
    exp = run_reduction_experiment(0, x=x, repetitions=1, engine=eng)
    assert exp.n == x.size and exp.input_kind == "user"
    assert exp.reference_sum == math.fsum(x)
    for r in exp.results:
        if r.ok:
            assert r.sum == exp.reference_sum and r.n == x.size


# ------------------------------------------------------ CUDA unavailable
_HIDDEN_GPU_SCRIPT = r"""
import json, sys
sys.path.insert(0, sys.argv[1])
from engine.native import load, ReduceMode, Status, NativeError
from engine.runner import run_reduction_experiment
eng = load()
info = eng.cuda_probe()
x = eng.fill_uniform_f64(1000, 1)
out = {"available": info.available, "probe_status": info.status.name}
r = eng.reduce_benchmark(ReduceMode.CUDA_BASIC, x, repetitions=1)
out["bench_status"] = r.status.name
out["bench_samples"] = r.compute.samples
try:
    eng.reduce_compute(ReduceMode.CUDA_OPTIMIZED, x)
    out["compute"] = "returned a value"
except NativeError as e:
    out["compute"] = e.status.name
exp = run_reduction_experiment(1000, repetitions=1, engine=eng)
out["rows"] = {row["mode"]: row["status"] for row in exp.summary_rows()}
print(json.dumps(out))
"""


def test_cuda_unavailable_is_reported_not_faked():
    """Hide the GPU from the CUDA runtime and check that CUDA modes fail
    loudly (CUDA_UNAVAILABLE) while CPU modes keep working."""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1")
    proc = subprocess.run([sys.executable, "-c", _HIDDEN_GPU_SCRIPT, str(ROOT)],
                          env=env, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    import json
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out["available"] is False
    assert out["probe_status"] == "CUDA_UNAVAILABLE"
    assert out["bench_status"] == "CUDA_UNAVAILABLE"
    assert out["bench_samples"] == 0           # no timings fabricated
    assert out["compute"] == "CUDA_UNAVAILABLE"
    assert out["rows"] == {"sequential": "OK", "openmp": "OK",
                           "cuda_basic": "CUDA_UNAVAILABLE", "cuda_optimized": "CUDA_UNAVAILABLE"}


def test_selftest_exit_code_without_gpu():
    exe = ROOT / "build" / "bin" / "pcl_selftest.exe"
    if not exe.is_file():
        pytest.skip("pcl_selftest.exe not built")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1")
    proc = subprocess.run([str(exe), "--only", "reduction", "--no-bench"], env=env,
                          capture_output=True, text=True, timeout=300)
    assert proc.returncode == 2, proc.stdout[-2000:]   # 2 = CUDA unavailable, CPU tests passed
    assert "CUDA             : UNAVAILABLE" in proc.stdout
    assert "cuda_basic      N/A" in proc.stdout
