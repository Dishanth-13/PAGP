"""Python-side tests of the native matrix multiplication engine.

These complement core/tools/pcl_selftest.cpp: they exercise the ctypes
bindings and compare against NumPy (float64) as an independent reference.

Run:  python -m pytest tests -v
"""
import numpy as np
import pytest

from engine import metrics
from engine.native import Mode, NativeError, Status, load
from engine.runner import run_matmul_experiment

SEED = 12345


@pytest.fixture(scope="module")
def eng():
    return load()


@pytest.fixture(scope="module")
def cuda_available(eng):
    return eng.cuda_probe().available


def _modes(cuda_available):
    modes = [Mode.SEQUENTIAL, Mode.OPENMP]
    if cuda_available:
        modes += [Mode.CUDA_GLOBAL, Mode.CUDA_TILED]
    return modes


def test_environment(eng):
    from engine.native import EXPECTED_API_VERSION
    assert eng.api_version() == EXPECTED_API_VERSION   # DLL and bindings agree
    assert eng.openmp_version() > 0, "library must be built with OpenMP"
    assert eng.openmp_max_threads() >= 1


def test_cuda_probe_reports_real_device(eng):
    info = eng.cuda_probe()
    if not info.available:
        pytest.skip(f"CUDA unavailable: {info.message}")
    assert info.device_count >= 1
    assert info.total_mem_mb > 0
    assert info.compute_capability


def test_fill_uniform_is_deterministic(eng):
    x1 = eng.fill_uniform((100, 37), SEED)
    x2 = eng.fill_uniform((100, 37), SEED)
    x3 = eng.fill_uniform((100, 37), SEED + 1)
    assert np.array_equal(x1, x2)
    assert not np.array_equal(x1, x3)
    assert x1.min() >= -1.0 and x1.max() < 1.0


@pytest.mark.parametrize("m,n,k", [(64, 64, 64), (100, 37, 53), (257, 129, 300), (1, 1, 1)])
def test_all_modes_match_numpy(eng, cuda_available, m, n, k):
    a = eng.fill_uniform((m, k), SEED)
    b = eng.fill_uniform((k, n), SEED + 1)
    expected = a.astype(np.float64) @ b.astype(np.float64)
    atol = 1e-4 * np.sqrt(k)
    for mode in _modes(cuda_available):
        c = eng.matmul_compute(mode, a, b, threads=4)
        np.testing.assert_allclose(c, expected, rtol=1e-4, atol=atol, err_msg=mode.label)


def test_openmp_is_bit_identical_to_sequential(eng):
    a = eng.fill_uniform((200, 150), SEED)
    b = eng.fill_uniform((150, 180), SEED + 1)
    seq = eng.matmul_compute(Mode.SEQUENTIAL, a, b)
    for t in (1, 2, 3, 8):
        assert np.array_equal(eng.matmul_compute(Mode.OPENMP, a, b, threads=t), seq)


def test_benchmark_reports_threads_and_timings(eng):
    a = eng.fill_uniform((128, 128), SEED)
    b = eng.fill_uniform((128, 128), SEED + 1)
    r = eng.matmul_benchmark(Mode.OPENMP, a, b, repetitions=3, threads=3)
    assert r.ok and r.validated and r.valid
    assert r.threads_used == 3
    assert r.compute.samples == 3
    assert r.compute.min_ms <= r.compute.median_ms <= r.compute.max_ms
    assert r.h2d.samples == 0  # no transfers for CPU modes


def test_cuda_benchmark_separates_kernel_and_transfers(eng, cuda_available):
    if not cuda_available:
        pytest.skip("CUDA unavailable")
    a = eng.fill_uniform((256, 256), SEED)
    b = eng.fill_uniform((256, 256), SEED + 1)
    r = eng.matmul_benchmark(Mode.CUDA_TILED, a, b, repetitions=3, warmup_runs=1)
    assert r.ok and r.valid
    assert r.compute.samples == r.h2d.samples == r.d2h.samples == r.end_to_end.samples == 3
    assert r.end_to_end.median_ms >= r.compute.median_ms
    assert r.cuda_block == (16, 16)


def test_validation_detects_corruption(eng):
    a = eng.fill_uniform((32, 32), SEED)
    b = eng.fill_uniform((32, 32), SEED + 1)
    ref = eng.matmul_compute(Mode.SEQUENTIAL, a, b)
    ref[5, 7] += 0.5
    r = eng.matmul_benchmark(Mode.SEQUENTIAL, a, b, repetitions=1, reference=ref)
    assert r.status == Status.VALIDATION_FAILED
    assert r.mismatches == 1


def test_invalid_arguments(eng):
    a = np.zeros((4, 3), dtype=np.float32)
    b = np.zeros((4, 3), dtype=np.float32)
    with pytest.raises(ValueError):
        eng.matmul_compute(Mode.SEQUENTIAL, a, b)          # shape mismatch caught in Python
    with pytest.raises(NativeError) as exc:
        eng.matmul_compute(99, a, b.T)                      # unknown mode caught natively
    assert exc.value.status == Status.INVALID_ARGUMENT
    r = eng.matmul_benchmark(Mode.SEQUENTIAL, a, b.T, repetitions=0)
    assert r.status == Status.INVALID_ARGUMENT
    # an unknown mode must come back as a status, not a Python exception
    r = eng.matmul_benchmark(42, a, b.T)
    assert r.status == Status.INVALID_ARGUMENT and r.mode == 42
    assert metrics.summarize([r])[0]["mode"] == "invalid(42)"


def test_runner_and_metrics(eng, cuda_available):
    exp = run_matmul_experiment(96, 80, 64, threads=2, repetitions=2, engine=eng)
    rows = {r["mode"]: r for r in exp.summary_rows()}
    assert rows["sequential"]["speedup"] == pytest.approx(1.0)
    assert rows["openmp"]["efficiency"] == pytest.approx(rows["openmp"]["speedup"] / 2)
    for label in ("cuda_global", "cuda_tiled"):
        if cuda_available:
            assert rows[label]["status"] == "OK" and rows[label]["valid"]
            assert rows[label]["efficiency"] is None   # never invented for GPUs
        else:
            assert rows[label]["status"] == "CUDA_UNAVAILABLE"
            assert rows[label]["speedup"] is None


def test_metric_formulas():
    assert metrics.speedup(100.0, 25.0) == pytest.approx(4.0)
    assert metrics.parallel_efficiency(4.0, 8) == pytest.approx(0.5)
    assert metrics.speedup(100.0, 0.0) is None
    assert metrics.parallel_efficiency(None, 8) is None
