"""Tests of the dashboard helpers (dashboard/ui) and of the Streamlit app.

* Pure helpers (validation, planning, history/CSV, charts, analysis) are
  tested directly; experiments are REAL tiny native runs - no fake data.
* The app is exercised with Streamlit's AppTest: every page renders, nothing
  runs on page load, an experiment can be run from the UI, the history can be
  exported and cleared.
* CUDA-unavailable behaviour is checked in subprocesses with the GPU hidden.
"""
import io
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "dashboard")]

from engine.native import load  # noqa: E402
from ui import analysis, charts  # noqa: E402
from ui.execution import plan_runs, problem_size, run_experiment  # noqa: E402
from ui.history import (FLAT_COLUMNS, add_experiment, config_differences, filter_history, flatten,  # noqa: E402
                        next_experiment_id, runs_for, summary_table, to_csv)
from ui.workload_config import (LIMITS, WORKLOAD_ORDER, WORKLOADS, count_runs, parse_int_list,  # noqa: E402
                                validate_config, visible_modes)

ALL_MODES = {k: [m.label for m in WORKLOADS[k].modes] for k in WORKLOAD_ORDER}
SMALL = {
    "matmul": dict(dims=[(48, 48, 48), (70, 33, 41)]),
    "reduction": dict(lengths=[1000, 50_003], input_kind="random"),
    "histogram": dict(lengths=[30_000], bins=[16, 256], distributions=["uniform", "concentrated"]),
    "sorting": dict(lengths=[2_000, 20_011], distributions=["uniform", "sorted"]),
    "monte_carlo": dict(samples=[100_000, 1_000_003], cuda_block=0, cuda_grid=0),
    "popeval": dict(items=[3001, 20_011], populations=[8], table_kind="realistic", population_kind="uniform",
                    options={}),
}


@pytest.fixture(scope="module")
def eng():
    return load()


@pytest.fixture(scope="module")
def cuda(eng):
    return eng.cuda_probe().available


def _cfg(workload, cuda, **over):
    modes = [m for m in ALL_MODES[workload] if cuda or not WORKLOADS[workload].mode_by_label(m).is_cuda]
    cfg = dict(SMALL[workload], modes=modes, threads=[2, 4], repetitions=2, warmup=None, seed=11)
    cfg.update(over)
    return cfg


@pytest.fixture(scope="module")
def history(eng, cuda):
    """One real experiment per workload (tiny sizes)."""
    hist = []
    for w in WORKLOAD_ORDER:
        rec = run_experiment(w, _cfg(w, cuda), cuda_available=cuda, experiment_id=next_experiment_id(hist),
                             engine=eng)
        hist = add_experiment(hist, rec)
    return hist


# ------------------------------------------------------------ registry
def test_registry_matches_engine_modes():
    from engine.native import HistMode, McMode, Mode, PopEvalMode, ReduceMode, SortMode
    enums = {"matmul": Mode, "reduction": ReduceMode, "histogram": HistMode, "sorting": SortMode,
             "monte_carlo": McMode, "popeval": PopEvalMode}
    assert len(WORKLOAD_ORDER) == 6
    for key, enum in enums.items():
        assert [m.label for m in WORKLOADS[key].modes] == [e.label for e in enum]
        assert [m.value for m in WORKLOADS[key].modes] == [int(e) for e in enum]
    assert len(WORKLOADS["monte_carlo"].modes) == 3          # single CUDA implementation


def test_visible_modes_hide_cuda_when_unavailable():
    for key in WORKLOAD_ORDER:
        assert all(not m.is_cuda for m in visible_modes(key, False))
        assert len(visible_modes(key, True)) == len(WORKLOADS[key].modes)


# ---------------------------------------------------------- validation
@pytest.mark.parametrize("workload", WORKLOAD_ORDER)
def test_valid_configs_pass(workload):
    v = validate_config(workload, _cfg(workload, True), cuda_available=True)
    assert v.ok, v.errors


@pytest.mark.parametrize("workload,over,needle", [
    ("matmul", dict(modes=[]), "at least one algorithm"),
    ("matmul", dict(dims=[(0, 4, 4)]), "m must be between"),
    ("matmul", dict(dims=[(5000, 4, 4)]), "m must be between"),
    ("matmul", dict(repetitions=0), "Repetitions"),
    ("matmul", dict(threads=[]), "thread count"),
    ("matmul", dict(threads=[0]), "OpenMP threads"),
    ("matmul", dict(modes=["sequential", "cuda_magic"]), "not an implementation"),
    ("reduction", dict(lengths=[]), "input length"),
    ("reduction", dict(lengths=[-5]), "Input length"),
    ("reduction", dict(input_kind="noise"), "Unknown reduction input"),
    ("histogram", dict(bins=[0]), "Bin count"),
    ("histogram", dict(bins=[70_000]), "Bin count"),
    ("histogram", dict(distributions=["gaussianish"]), "Unknown histogram distribution"),
    ("sorting", dict(lengths=[LIMITS["sorting_n"] + 1]), "Input length"),
    ("sorting", dict(distributions=[]), "dataset"),
    ("monte_carlo", dict(samples=[0]), "Samples"),
    ("monte_carlo", dict(cuda_block=33), "multiple of 32"),
    ("monte_carlo", dict(cuda_grid=-1), "CUDA grid size"),
    ("monte_carlo", dict(seed=-1), "Seed"),
    ("popeval", dict(items=[]), "item count"),
    ("popeval", dict(populations=[0]), "Population P"),
    ("popeval", dict(items=[4_000_000], populations=[4096]), "exceeds the interactive limit"),
    ("popeval", dict(table_kind="exact", items=[1_000_000]), "Exact-integer tables"),
    ("popeval", dict(options={"cand_tile": 3}), "cand_tile"),
    ("popeval", dict(options={"cuda_block_size": 48}), "multiple of 32"),
    ("popeval", dict(options={"cand_tile": 8, "cuda_block_size": 512}), "not available with T = 8"),
    ("popeval", dict(options={"bogus": 1}), "Unknown population-fitness option"),
])
def test_invalid_configs_rejected(workload, over, needle):
    v = validate_config(workload, _cfg(workload, True, **over), cuda_available=True)
    assert not v.ok
    assert any(needle.lower() in e.lower() for e in v.errors), v.errors


def test_cuda_modes_rejected_when_unavailable():
    v = validate_config("sorting", _cfg("sorting", True), cuda_available=False)
    assert not v.ok and any("needs CUDA" in e for e in v.errors)


def test_warnings_and_run_limit():
    v = validate_config("matmul", _cfg("matmul", True, modes=["openmp", "cuda_tiled"]), True)
    assert v.ok and any("speedup" in w.lower() for w in v.warnings)       # no sequential baseline
    big = _cfg("histogram", True, lengths=[1000, 2000, 3000], bins=[16, 32, 64, 128],
               distributions=["uniform", "normal", "skewed", "concentrated"], threads=[1, 2])
    assert count_runs("histogram", big) == 96
    assert any("limit" in e for e in validate_config("histogram", big, True).errors)
    # thread counts do not multiply runs when OpenMP is not selected
    assert count_runs("histogram", dict(big, modes=["sequential"])) == 48


def test_parse_int_list():
    assert parse_int_list("1000, 2e6; 5_000") == ([1000, 2_000_000, 5000], [])
    vals, errs = parse_int_list("12, 1.5, abc")
    assert vals == [12] and len(errs) == 2
    assert parse_int_list("") == ([], [])


# ------------------------------------------------------------ planning
def test_plan_runs_and_sizes():
    cfg = _cfg("histogram", True)
    plans = plan_runs("histogram", cfg)
    assert len(plans) == 2 * 2 * 1 * 2          # distributions x bins x lengths x threads
    assert {p.threads for p in plans} == {2, 4}
    no_omp = plan_runs("histogram", dict(cfg, modes=["sequential"]))
    assert len(no_omp) == 4 and {p.threads for p in no_omp} == {0}
    assert problem_size("matmul", {"m": 64, "n": 64, "k": 64}) == 64
    assert problem_size("monte_carlo", {"samples": 10}) == 10
    assert problem_size("sorting", {"n": 77}) == 77


# ---------------------------------------------- real execution + history
def test_all_workloads_execute_and_validate(history, cuda):
    assert [e["workload"] for e in history] == list(WORKLOAD_ORDER)
    for e in history:
        assert e["status"] == "ok", (e["workload"], e["errors"])
        modes = {row["mode"] for r in e["runs"] for row in r["rows"]}
        assert modes == set(_cfg(e["workload"], cuda)["modes"])
        for r in e["runs"]:
            assert r["error"] is None
            assert all(row["status"] == "OK" and row["valid"] for row in r["rows"])
    hist = next(e for e in history if e["workload"] == "histogram")
    run = hist["runs"][0]
    assert sum(run["extra"]["counts"]) + run["extra"]["out_of_range"] == run["params"]["n"]
    mc = next(e for e in history if e["workload"] == "monte_carlo")
    for r in mc["runs"]:
        assert r["extra"]["pi_estimate"] == pytest.approx(4 * r["extra"]["inside"] / r["params"]["samples"])
        assert {row["inside"] for row in r["rows"]} == {r["extra"]["inside"]}   # identical in every mode


def test_flatten_never_turns_missing_into_zero(history, cuda):
    df = flatten(history)
    assert list(df.columns) == FLAT_COLUMNS
    cpu = df[~df["is_cuda"].astype(bool)]
    assert cpu["h2d_ms"].isna().all() and cpu["d2h_ms"].isna().all()       # CPU: no transfers
    assert df[df["mode"] == "sequential"]["efficiency"].isna().all()
    if cuda:
        mc_gpu = df[(df["workload"] == "monte_carlo") & df["is_cuda"].astype(bool)]
        assert mc_gpu["h2d_ms"].isna().all() and mc_gpu["d2h_ms"].notna().all()
        assert df[df["is_cuda"].astype(bool)]["efficiency"].isna().all()   # no invented GPU efficiency
    omp = df[df["mode"] == "openmp"]
    assert (omp["efficiency"] - omp["speedup"] / omp["threads"]).abs().max() < 1e-9


def test_csv_export_roundtrip(history):
    text = to_csv(history)
    back = pd.read_csv(io.StringIO(text))
    flat = flatten(history)
    assert list(back.columns) == FLAT_COLUMNS and len(back) == len(flat)
    assert back["h2d_ms"].isna().sum() == flat["h2d_ms"].isna().sum()    # empty cells, not zeros
    assert set(back["workload"]) == set(WORKLOAD_ORDER)
    assert ",0.0," not in text.replace(",0.0,0", "")                       # sanity: no fake zero columns


def test_history_helpers(history):
    assert next_experiment_id(history) == f"EXP-{len(history) + 1:04d}"
    assert next_experiment_id([]) == "EXP-0001"
    assert len(filter_history(history, "sorting")) == 1 and len(filter_history(history, "all")) == len(history)
    table = summary_table(history)
    assert list(table["ID"]) == [e["id"] for e in history]
    srt = next(e for e in history if e["workload"] == "sorting")
    runs = runs_for(history, [srt["id"]])
    assert len(runs) == len(srt["runs"])
    diffs = config_differences(runs, "sorting")
    assert set(diffs) == {"n", "distribution", "threads"}
    same = [r for r in runs if r["params"] == runs[0]["params"] and r["threads"] == runs[0]["threads"]]
    assert config_differences(same, "sorting") == {}


# --------------------------------------------------------------- charts
def test_charts_build_from_real_results(history):
    df = flatten(history)
    for e in history:
        spec = WORKLOADS[e["workload"]]
        order = [m.label for m in spec.modes]
        sub = df[df["experiment_id"] == e["id"]]
        run0 = sub[sub["run"] == e["runs"][0]["label"]]
        for fig in (charts.time_breakdown(run0, order), charts.speedup_bars(run0),
                    charts.throughput_bars(run0, spec.throughput_unit, order)):
            assert isinstance(fig, go.Figure) and len(fig.data) > 0
        scaling = charts.scaling_lines(sub, "end_to_end_ms", order, "t", "ms")
        if sub["size"].nunique() >= 2:
            assert len(scaling.data) == len(set(sub["mode"]))              # one line per mode
        else:
            assert len(scaling.data) == 0 and scaling.layout.annotations    # explains what is missing
    hist = next(e for e in history if e["workload"] == "histogram")
    run = hist["runs"][0]
    fig = charts.histogram_distribution(run["extra"]["counts"], run["extra"]["value_range"], "h")
    assert list(fig.data[0].y) == run["extra"]["counts"]
    mc = next(e for e in history if e["workload"] == "monte_carlo")
    pts = pd.DataFrame([{"samples": r["params"]["samples"], **r["extra"]} for r in mc["runs"]])
    assert len(charts.mc_accuracy(pts).data) == 1 and len(charts.mc_error(pts).data) == 2
    assert len(charts.efficiency_vs_threads(df[df["workload"] == "monte_carlo"]).data) >= 3


def test_charts_empty_states():
    empty = flatten([])
    fig = charts.scaling_lines(empty, "speedup", [], "t", "x")
    assert len(fig.data) == 0 and fig.layout.annotations                     # explanatory note, no fake data
    assert len(charts.histogram_distribution([], [0, 1], "h").data) == 0


# ------------------------------------------------------------- analysis
def test_observations_are_data_driven(history):
    df = flatten(history)
    obs = analysis.all_observations(df)
    topics = {o.topic for o in obs}
    assert "CPU/GPU crossover" in topics and "Thread scalability" in topics
    assert "Statistical error" in topics
    for o in obs:
        assert any(ch.isdigit() for ch in o.text)        # every observation quotes measured numbers
    assert analysis.all_observations(flatten([])) == []


# ---------------------------------------------------- CUDA unavailable
_HIDDEN = r"""
import json, sys
sys.path[:0] = [sys.argv[1], sys.argv[1] + r"\dashboard"]
from engine.native import load
from ui.execution import run_experiment
from ui.workload_config import visible_modes, validate_config, WORKLOADS
eng = load()
avail = eng.cuda_probe().available
out = {"available": avail, "visible": [m.label for m in visible_modes("sorting", avail)]}
cfg = dict(lengths=[1000], distributions=["uniform"], modes=["sequential", "cuda_radix_basic"],
           threads=[], repetitions=1, warmup=None, seed=1)
out["validation"] = validate_config("sorting", cfg, avail).errors
# A stale probe that still claims CUDA: the run must report CUDA_UNAVAILABLE, not fall back.
rec = run_experiment("sorting", cfg, cuda_available=True, experiment_id="EXP-0001", engine=eng)
out["status"] = rec["status"]
out["rows"] = {r["mode"]: r["status"] for r in rec["runs"][0]["rows"]}
print(json.dumps(out))
"""


def test_cuda_unavailable_handling():
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1")
    proc = subprocess.run([sys.executable, "-c", _HIDDEN, str(ROOT)], env=env, capture_output=True,
                          text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out["available"] is False
    assert out["visible"] == ["sequential", "openmp"]                      # CUDA variants hidden
    assert any("needs CUDA" in e for e in out["validation"])
    assert out["rows"] == {"sequential": "OK", "cuda_radix_basic": "CUDA_UNAVAILABLE"}
    assert out["status"] == "partial"                                      # never reported as ok


# ---------------------------------------------------------- Streamlit app
PAGES = ["pages/01_Overview.py", "pages/02_Experiment_Workspace.py", "pages/03_Comparison_Studio.py",
         "pages/04_Performance_Analytics.py", "pages/05_Experiment_History.py", "pages/06_About.py"]


def _app():
    from streamlit.testing.v1 import AppTest
    return AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=300)


def test_every_page_renders_and_nothing_runs_on_load():
    at = _app()
    at.run()
    assert not at.exception
    for page in PAGES:
        at.switch_page(page).run()
        assert not at.exception, (page, [e.value for e in at.exception])
    assert at.session_state["history"] == []                               # no benchmark on page load
    at.switch_page(PAGES[0]).run()
    assert any("Loaded" in str(md.value) for md in at.markdown)            # real engine status


def test_run_export_and_clear_from_ui(cuda):
    at = _app()
    at.run()
    at.switch_page(PAGES[1]).run()
    at.radio(key="ws_workload").set_value("reduction").run()
    at.button_group(key="red_len_presets").set_value([10_000]).run()
    at.number_input(key="reduction_reps").set_value(2).run()
    run_btn = next(b for b in at.button if b.label == "Run experiment")
    run_btn.click().run()
    assert not at.exception, [e.value for e in at.exception]
    hist = at.session_state["history"]
    assert len(hist) == 1 and hist[0]["workload"] == "reduction" and hist[0]["status"] == "ok"
    assert any(s.value.startswith("Reduction — EXP-0001 finished") for s in at.success)
    assert len(at.dataframe) >= 1                                          # results table rendered

    for page in PAGES:                                                      # pages render with data
        at.switch_page(page).run()
        assert not at.exception, (page, [e.value for e in at.exception])

    at.switch_page(PAGES[4]).run()                                          # history page
    assert any(b.label == "Clear history…" for b in at.button)
    next(b for b in at.button if b.label == "Clear history…").click().run()
    assert any("cannot be undone" in w.value for w in at.warning)          # confirmation required
    next(b for b in at.button if b.label == "Cancel").click().run()
    assert len(at.session_state["history"]) == 1                           # cancel keeps the data
    next(b for b in at.button if b.label == "Clear history…").click().run()
    next(b for b in at.button if b.label == "Yes, clear history").click().run()
    assert at.session_state["history"] == []


_HIDDEN_APP = r"""
import sys
from streamlit.testing.v1 import AppTest
at = AppTest.from_file(sys.argv[1] + r"\dashboard\app.py", default_timeout=300)
at.run()
at.switch_page("pages/02_Experiment_Workspace.py").run()
assert not at.exception, [e.value for e in at.exception]
modes = at.button_group(key="matmul_modes").options
print("OPTIONS", [o.content if hasattr(o, "content") else o for o in modes])
print("WARNINGS", [w.value for w in at.warning])
"""


def test_app_hides_cuda_when_unavailable():
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1")
    proc = subprocess.run([sys.executable, "-c", _HIDDEN_APP, str(ROOT)], env=env, capture_output=True,
                          text=True, timeout=300, cwd=str(ROOT))
    assert proc.returncode == 0, proc.stderr[-3000:]
    out = proc.stdout
    assert "CUDA" not in out.split("OPTIONS", 1)[1].split("\n", 1)[0]      # no CUDA option offered
    assert "CUDA unavailable" in out                                       # explained to the user


# ------------------------------------------------------ Workload 6 frontend
def test_popeval_experiment_record(history, cuda):
    rec = next(e for e in history if e["workload"] == "popeval")
    df = flatten([rec])
    assert set(df["mode"]) == set(ALL_MODES["popeval"]) if cuda else {"sequential", "openmp"}
    ok = df[df["status"] == "OK"]
    assert ok["valid"].all() and ok["population"].eq(8).all()
    assert ok["max_error_ratio"].notna().all() and ok["host_bytes"].notna().all()
    assert set(ok[ok["mode"] == "openmp"]["variant"]) == {"pop/static"}       # resolved, not requested
    if cuda:
        gpu = ok[ok["is_cuda"].astype(bool)]
        assert gpu["transfer_overhead"].between(0, 1).all() and gpu["regs_per_thread"].gt(0).all()
        opt = ok[ok["mode"] == "cuda_optimized"].iloc[0]
        assert opt["variant"].startswith("T2 SoA u8 resident shuffle 2-stage")
        assert opt["table_upload_ms"] > 0
    cpu = ok[~ok["is_cuda"].astype(bool)]
    assert cpu["transfer_overhead"].isna().all() and cpu["device_bytes"].isna().all()


def test_popeval_options_reach_only_selected_modes(eng, cuda):
    cfg = _cfg("popeval", cuda, items=[2003], populations=[4], modes=["sequential", "openmp"],
               options={"omp_strategy": 2, "omp_schedule": 2})
    rec = run_experiment("popeval", cfg, cuda_available=cuda, experiment_id="EXP-0099", engine=eng)
    rows = {r["mode"]: r for r in rec["runs"][0]["rows"]}
    assert rec["status"] == "ok" and rows["openmp"]["status"] == "OK"
    assert rec["runs"][0]["extra"]["resolved"]["openmp"]["omp_strategy"] == 2


def test_driver_runs_reader(tmp_path):
    from engine import popeval_experiments as px
    from ui import driver_runs
    eng = load()
    out = tmp_path / "runs" / "r1"
    plan = px.Plan("custom", ["T"], 2, custom=[px._cfg("T", "seq", 0, (1001, 2), reps=2)])
    px.Driver(eng, plan, out, log=lambda *_: None).run()
    runs = driver_runs.list_runs(tmp_path)
    assert len(runs) == 1 and runs[0]["status"] == "complete" and runs[0]["counts"] == {"completed": 1}
    df = driver_runs.records(runs[0]["path"])
    assert len(df) == 1 and df["compute_median_ms"].iloc[0] > 0
    assert driver_runs.list_runs(tmp_path / "missing") == []
    assert analysis.driver_observations(df) == [] or all(any(c.isdigit() for c in o.text)
                                                          for o in analysis.driver_observations(df))


def test_new_charts_handle_missing_data():
    import pandas as pd
    empty = flatten([])
    for fig in (charts.overhead_bars(empty), charts.memory_bars(empty), charts.compute_vs_e2e(empty),
                charts.ablation_chart(pd.DataFrame()), charts.tile_block_chart(pd.DataFrame()),
                charts.registers_chart(pd.DataFrame()),
                charts.metric_bars(pd.DataFrame(columns=["x", "y"]), "x", "y", "t", "u")):
        assert isinstance(fig, go.Figure) and len(fig.data) == 0


def test_workspace_switches_workloads_and_keeps_config():
    at = _app()
    at.run()
    at.switch_page(PAGES[1]).run()
    for w in WORKLOAD_ORDER:
        at.radio(key="ws_workload").set_value(w).run()
        assert not at.exception, (w, [e.value for e in at.exception])
        assert at.button_group(key=f"{w}_modes") is not None
    at.radio(key="ws_workload").set_value("reduction").run()
    at.number_input(key="reduction_reps").set_value(7).run()
    at.radio(key="ws_workload").set_value("popeval").run()
    assert at.button_group(key="pe_items_presets") is not None
    assert at.selectbox(key="pe_tile") is not None
    at.radio(key="ws_workload").set_value("reduction").run()
    assert at.number_input(key="reduction_reps").value == 7          # per-workload state preserved
    assert at.session_state["history"] == []                         # nothing ran


def test_popeval_run_from_ui(cuda):
    at = _app()
    at.run()
    at.switch_page(PAGES[1]).run()
    at.radio(key="ws_workload").set_value("popeval").run()
    at.button_group(key="pe_items_presets").set_value([10_000]).run()
    at.button_group(key="pe_pop_presets").set_value([16]).run()
    at.number_input(key="popeval_reps").set_value(3).run()
    next(b for b in at.button if b.label == "Run experiment").click().run()
    assert not at.exception, [e.value for e in at.exception]
    rec = at.session_state["history"][0]
    assert rec["workload"] == "popeval" and rec["status"] == "ok"
    modes = {r["mode"] for r in rec["runs"][0]["rows"]}
    assert modes == ({"sequential", "openmp", "cuda_basic", "cuda_optimized"} if cuda else {"sequential", "openmp"})
    for page in PAGES:
        at.switch_page(page).run()
        assert not at.exception, (page, [e.value for e in at.exception])
