"""metrics.summarize: runs that failed validation are excluded from every
performance comparison (D2), for all five existing workloads.

A VALIDATION_FAILED run keeps its measured timings in the table, but gets no
speedup, kernel speedup, efficiency or throughput, and a failed sequential
run is never the speedup baseline.

Run:  python -m pytest tests -v
"""
import pytest

from engine import metrics
from engine import native as nv
from engine.native import Status

# (C result struct, Python result class, mode enum, extra from_c args)
WORKLOADS = {
    "matmul": (nv.PclMatmulResult, nv.MatmulBenchResult, nv.Mode),
    "reduction": (nv.PclReduceResult, nv.ReduceBenchResult, nv.ReduceMode),
    "histogram": (nv.PclHistResult, nv.HistBenchResult, nv.HistMode),
    "sorting": (nv.PclSortResult, nv.SortBenchResult, nv.SortMode),
    "monte_carlo": (nv.PclMcResult, nv.McBenchResult, nv.McMode),
}


def _stats(ms):
    s = nv.PclTimingStats()
    s.median_ms = s.min_ms = s.max_ms = s.mean_ms = ms
    s.samples = 5
    return s


def _result(workload, mode, status, ms, threads=1):
    cstruct, pycls, _ = WORKLOADS[workload]
    r = cstruct()
    r.status = int(status)
    r.mode = int(mode)
    r.threads_used = threads
    r.validated = 1
    r.valid = 1 if status == Status.OK else 0
    r.compute = _stats(ms)
    r.end_to_end = _stats(ms)
    if int(mode) >= 2:
        r.h2d = _stats(0.1)
        r.d2h = _stats(0.1)
    for name, value in (("n", 1000), ("samples", 1000), ("m", 10), ("k", 10), ("bins", 16),
                        ("max_value", 100)):
        if hasattr(r, name):
            setattr(r, name, value)
    for name in ("gflops", "throughput_gbs", "throughput_melems", "throughput_msamples"):
        if hasattr(r, name):
            setattr(r, name, 123.0)
    return pycls.from_c(r)


@pytest.mark.parametrize("workload", list(WORKLOADS))
def test_validation_failed_runs_get_no_speedup(workload):
    modes = list(WORKLOADS[workload][2])
    results = [_result(workload, modes[0], Status.OK, 100.0),
               _result(workload, modes[1], Status.VALIDATION_FAILED, 10.0, threads=4),
               _result(workload, modes[2], Status.VALIDATION_FAILED, 5.0)]
    if len(modes) > 3:
        results.append(_result(workload, modes[3], Status.OK, 20.0))
    rows = metrics.summarize(results)
    seq, omp, cuda = rows[0], rows[1], rows[2]
    assert seq["speedup"] == pytest.approx(1.0)
    for failed in (omp, cuda):
        assert failed["status"] == "VALIDATION_FAILED" and failed["valid"] is False
        assert failed["compute_median_ms"] is not None and failed["end_to_end_ms"] is not None
        for key in ("speedup", "kernel_speedup", "efficiency", "gflops", "throughput_gbs",
                    "throughput_melems"):
            assert failed[key] is None, (workload, key)
    assert cuda["h2d_ms"] == pytest.approx(0.1)          # measured timings are still shown
    if len(modes) > 3:
        ok = rows[3]
        assert ok["speedup"] == pytest.approx(5.0) and ok["kernel_speedup"] == pytest.approx(5.0)


@pytest.mark.parametrize("workload", list(WORKLOADS))
def test_failed_sequential_run_is_not_a_baseline(workload):
    modes = list(WORKLOADS[workload][2])
    rows = metrics.summarize([_result(workload, modes[0], Status.VALIDATION_FAILED, 100.0),
                              _result(workload, modes[1], Status.OK, 25.0, threads=4)])
    assert rows[0]["speedup"] is None
    assert rows[1]["speedup"] is None and rows[1]["efficiency"] is None   # no valid baseline
    assert rows[1]["compute_median_ms"] == pytest.approx(25.0)


@pytest.mark.parametrize("workload", list(WORKLOADS))
def test_ok_runs_unchanged(workload):
    modes = list(WORKLOADS[workload][2])
    rows = metrics.summarize([_result(workload, modes[0], Status.OK, 100.0),
                              _result(workload, modes[1], Status.OK, 25.0, threads=4)])
    assert rows[1]["speedup"] == pytest.approx(4.0)
    assert rows[1]["efficiency"] == pytest.approx(1.0)
