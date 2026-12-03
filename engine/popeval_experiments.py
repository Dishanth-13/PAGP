"""Workload 6 experiment driver: the approved bounded matrix (E1-E4), the smoke
test, persistence and resume.

Matrix (docs/workload6_spec.md, section 8; unchanged from the approved design):

  cells    N in {1e4, 1e5, 1e6} x P in {64, 256, 1024}, without 1e6 x 1024 (8)
  reps     15 measured repetitions (warm-up: 1 CPU run, 2 GPU runs + the GPU
           500 ms minimum), realistic on-prem tables, error-bound validation
  E1       modes 0-3 at their defaults x 8 cells                          32
  E2       OpenMP strategy {pop, item} x schedule {static, dynamic} x
           threads {1, 2, 4, physical, logical} (duplicates removed)
           x cells {N1e6/P64, N1e4/P1024}                                 <= 40
  E3a      mode 3 cumulative ablation S0 -> S6 at N1e5/P1024               7
  E3b      leave one of S1-S5 out of the S5 configuration                  5
  E3c      T {1, 2, 4, 8} x block {128, 256} on the S4 switches            8
  E4       mode 3 defaults, block {64, 128, 256, 512} at N1e5/P1024        4

  S0 = the mode 2 baseline switches through the mode 3 code path, then
  S1 resident tables, S2 1-byte genes, S3 SoA, S4 warp shuffle,
  S5 tile T = the better of 2 and 4, S6 FP64 atomics.
  "Better" is the lower median compute time of the E3c configurations
  (T = 2, block 256) and (T = 4, block 256), which are exactly the S4
  switches with that tile; they are run first if missing, and the choice is
  stored in the manifest (a resumed run reuses it).

Smoke (correctness only, separate directory results/popeval/smoke/): exact
integer tables, bit-exact validation, 3 repetitions, N {4099, 100003} x
P {7, 64}; modes 0-3 at defaults, S0 and S6 (S6 uses T = 2 because smoke
does not measure), and one OpenMP configuration per strategy with threads
{1, logical}.

Persistence (one directory per run):
  results.jsonl   one record per finished configuration, flushed + fsync'ed
  manifest.json   rewritten atomically (temp file + os.replace) after every
                  record: request, provenance, per-group state, S5 choice
  results.csv     flat export of the JSONL (also: --export-csv DIR)
  summary.json    machine-readable summary per group (speedups only between
                  completed records of the same cell)

Record status: completed | failed_validation | failed_error | skipped_resource
| unavailable | unsupported. Every status is terminal; an interrupted
configuration has no record and is run again by --resume. Resume is refused
when the git commit, the native build or the matrix hash differ.

Nothing is ever adapted: no N/P shrinking, no switch changes, no CPU fallback.
A configuration that does not fit the memory estimate is recorded as
skipped_resource before any input is generated.

Usage:
    python -m engine.popeval_experiments --smoke
    python -m engine.popeval_experiments --full
    python -m engine.popeval_experiments --group E1 E3a
    python -m engine.popeval_experiments --group E4 --dry-run
    python -m engine.popeval_experiments --resume results/popeval/<run_id>
    python -m engine.popeval_experiments --export-csv results/popeval/<run_id>
"""
from __future__ import annotations

import argparse
import csv
import ctypes
import datetime as _dt
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Optional, Sequence

import numpy as np

from .native import (NativeEngine, NativeError, PopEvalMode, PopEvalValueKind, PopulationKind,
                     Status, load, popeval_spec)

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results" / "popeval"
SEED = 20251201
FULL_REPS = 15
SMOKE_REPS = 3
CPU_WARMUP = 1
GPU_WARMUP = 2
GROUPS = ("E1", "E2", "E3a", "E3b", "E3c", "E4")
CELLS = tuple((n, p) for n in (10_000, 100_000, 1_000_000) for p in (64, 256, 1024)
              if not (n == 1_000_000 and p == 1024))
E2_CELLS = ((1_000_000, 64), (10_000, 1024))
E3_CELL = (100_000, 1024)
SMOKE_CELLS = tuple((n, p) for n in (4099, 100003) for p in (7, 64))

# Mode 3 switch stages (cumulative). S5's tile is decided at run time.
S0 = dict(tables=2, gene_bytes=4, layout=1, block_reduce=1, cand_tile=1, final_reduce=1,
          cuda_block_size=256)
STAGE_CHANGES = (("S1", "tables", 1), ("S2", "gene_bytes", 1), ("S3", "layout", 2),
                 ("S4", "block_reduce", 2), ("S5", "cand_tile", None), ("S6", "final_reduce", 2))
S5_CANDIDATES = (2, 4)
TERMINAL = ("completed", "failed_validation", "failed_error", "skipped_resource", "unavailable",
            "unsupported")


# ============================================================ configuration
@dataclass(frozen=True)
class Config:
    group: str
    label: str
    mode: int
    n_items: int
    population: int
    spec: tuple = ()               # sorted (field, value) pairs; 0 / absent = mode default
    threads: int = 0               # OpenMP threads (0 = default)
    table_kind: str = "realistic"  # realistic | exact
    reps: int = FULL_REPS

    @property
    def spec_dict(self) -> dict:
        return dict(self.spec)

    @property
    def cell(self) -> tuple:
        return (self.n_items, self.population, self.table_kind)

    def key(self) -> dict:
        return {"group": self.group, "label": self.label, "mode": self.mode, "n_items": self.n_items,
                "population": self.population, "spec": self.spec_dict, "threads": self.threads,
                "table_kind": self.table_kind, "reps": self.reps, "seed": SEED}

    @property
    def config_id(self) -> str:
        blob = json.dumps(self.key(), sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:16]


def _cfg(group, label, mode, cell, spec=None, threads=0, table_kind="realistic", reps=FULL_REPS):
    return Config(group, label, int(mode), int(cell[0]), int(cell[1]),
                  tuple(sorted((spec or {}).items())), int(threads), table_kind, int(reps))


def physical_and_logical_cores() -> tuple[Optional[int], int]:
    logical = os.cpu_count() or 1
    physical = None
    if sys.platform == "win32":
        try:
            out = subprocess.run(
                ["powershell", "-NoProfile", "-Command",
                 "(Get-CimInstance Win32_Processor | Measure-Object NumberOfCores -Sum).Sum"],
                capture_output=True, text=True, timeout=30)
            physical = int(out.stdout.strip())
        except (OSError, ValueError, subprocess.SubprocessError):
            physical = None
    return physical, logical


def e2_threads() -> list[int]:
    physical, logical = physical_and_logical_cores()
    out = []
    for t in (1, 2, 4, physical, logical):
        if t and t not in out:
            out.append(int(t))
    return out


def stage_specs(s5_tile: Optional[int]) -> list[tuple[str, dict]]:
    """S0..S6 as cumulative switch sets (S5 / S6 need the chosen tile)."""
    spec = dict(S0)
    stages = [("S0", dict(spec))]
    for name, fld, value in STAGE_CHANGES:
        spec[fld] = s5_tile if value is None else value
        stages.append((name, dict(spec)))
    return stages


def matrix(groups: Sequence[str], reps: int = FULL_REPS, s5_tile: Optional[int] = None,
           threads: Optional[Sequence[int]] = None) -> list[Config]:
    """Configurations of the requested groups. E3a S5/S6 and E3b need
    s5_tile; with s5_tile None they are left out (see plan_groups)."""
    out: list[Config] = []
    if "E1" in groups:
        for cell in CELLS:
            for mode in PopEvalMode:
                out.append(_cfg("E1", f"{mode.label}", mode, cell, reps=reps))
    if "E2" in groups:
        for cell in E2_CELLS:
            for strategy, sname in ((1, "pop"), (2, "item")):
                for schedule, cname in ((1, "static"), (2, "dynamic")):
                    for t in dict.fromkeys(threads or e2_threads()):   # duplicates removed
                        out.append(_cfg("E2", f"openmp {sname} {cname} x{t}", PopEvalMode.OPENMP, cell,
                                        dict(omp_strategy=strategy, omp_schedule=schedule), t, reps=reps))
    stages = dict(stage_specs(s5_tile))
    if "E3a" in groups:
        for name, spec in stage_specs(s5_tile):
            if name in ("S5", "S6") and s5_tile is None:
                continue
            out.append(_cfg("E3a", name + (f" (T={s5_tile})" if name in ("S5", "S6") else ""),
                            PopEvalMode.CUDA_OPTIMIZED, E3_CELL, spec, reps=reps))
    if "E3b" in groups and s5_tile is not None:
        s5 = stages["S5"]
        for name, fld, _ in STAGE_CHANGES[:5]:
            spec = dict(s5)
            spec[fld] = S0[fld]
            out.append(_cfg("E3b", f"S5 (T={s5_tile}) without {name}", PopEvalMode.CUDA_OPTIMIZED,
                            E3_CELL, spec, reps=reps))
    if "E3c" in groups:
        for t in (1, 2, 4, 8):
            for block in (128, 256):
                spec = dict(stages["S4"], cand_tile=t, cuda_block_size=block)
                out.append(_cfg("E3c", f"S4 T={t} block {block}", PopEvalMode.CUDA_OPTIMIZED,
                                E3_CELL, spec, reps=reps))
    if "E4" in groups:
        for block in (64, 128, 256, 512):
            out.append(_cfg("E4", f"mode 3 defaults block {block}", PopEvalMode.CUDA_OPTIMIZED,
                            E3_CELL, dict(cuda_block_size=block), reps=reps))
    return out


def s5_probe_configs(reps: int) -> list[Config]:
    """The E3c configurations that decide S5's tile."""
    return [c for c in matrix(["E3c"], reps) if c.spec_dict["cuda_block_size"] == 256
            and c.spec_dict["cand_tile"] in S5_CANDIDATES]


def smoke_matrix(threads: Optional[Sequence[int]] = None) -> list[Config]:
    logical = os.cpu_count() or 1
    stages = dict(stage_specs(2))
    out = []
    for cell in SMOKE_CELLS:
        for mode in PopEvalMode:
            out.append(_cfg("smoke", mode.label, mode, cell, table_kind="exact", reps=SMOKE_REPS))
        for name in ("S0", "S6"):
            out.append(_cfg("smoke", f"{name}" + (" (T=2)" if name == "S6" else ""),
                            PopEvalMode.CUDA_OPTIMIZED, cell, stages[name], table_kind="exact",
                            reps=SMOKE_REPS))
        for strategy, sname in ((1, "pop"), (2, "item")):
            for t in (threads or sorted({1, logical})):
                out.append(_cfg("smoke", f"openmp {sname} static x{t}", PopEvalMode.OPENMP, cell,
                                dict(omp_strategy=strategy, omp_schedule=1), t, table_kind="exact",
                                reps=SMOKE_REPS))
    return out


def matrix_hash(request: dict) -> str:
    """Hash of everything that defines the matrix (not of run-time choices)."""
    if request["kind"] == "custom":
        keys = [c["key"] for c in request["configs"]]
    else:
        threads = request.get("e2_threads")
        if request["kind"] == "smoke":
            cfgs = smoke_matrix(threads)
        else:
            cfgs = matrix(request["groups"], request["reps"], None, threads)
        keys = [c.key() for c in cfgs]
    blob = json.dumps({"request": {k: v for k, v in request.items() if k != "configs"},
                       "configs": keys}, sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


# ============================================================== provenance
def git_info() -> dict:
    def run(*args):
        try:
            return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True,
                                  timeout=30).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""
    commit = run("rev-parse", "HEAD")
    return {"commit": commit or None, "branch": run("rev-parse", "--abbrev-ref", "HEAD") or None,
            "dirty": bool(run("status", "--porcelain", "--untracked-files=no"))}


def _total_ram_bytes() -> Optional[int]:
    if sys.platform != "win32":
        return None

    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_uint32), ("dwMemoryLoad", ctypes.c_uint32),
                    ("ullTotalPhys", ctypes.c_uint64), ("ullAvailPhys", ctypes.c_uint64),
                    ("ullTotalPageFile", ctypes.c_uint64), ("ullAvailPageFile", ctypes.c_uint64),
                    ("ullTotalVirtual", ctypes.c_uint64), ("ullAvailVirtual", ctypes.c_uint64),
                    ("ullAvailExtendedVirtual", ctypes.c_uint64)]
    m = MEMORYSTATUSEX()
    m.dwLength = ctypes.sizeof(m)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
        return None
    return int(m.ullTotalPhys)


def _cpu_model() -> str:
    if sys.platform == "win32":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                return str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    return platform.processor()


def environment(eng: NativeEngine) -> dict:
    physical, logical = physical_and_logical_cores()
    probe = eng.cuda_probe()
    gpu = {"available": probe.available, "message": probe.message}
    if probe.available:
        gpu.update(name=probe.name, compute_capability=probe.compute_capability,
                   multiprocessors=probe.multiprocessors, total_mem_mb=probe.total_mem_mb,
                   driver_version=probe.driver_version, runtime_version=probe.runtime_version)
    return {
        "cpu": {"model": _cpu_model(), "physical_cores": physical, "logical_cores": logical,
                "openmp_max_threads": eng.openmp_max_threads()},
        "ram_bytes": _total_ram_bytes(),
        "os": {"system": platform.system(), "release": platform.release(),
               "version": platform.version()},
        "gpu": gpu,
        "build": eng.build_info(),
        "library": str(eng.path),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "git": git_info(),
    }


# ================================================================= records
def _stats(s) -> dict:
    return {"median_ms": s.median_ms, "min_ms": s.min_ms, "max_ms": s.max_ms, "mean_ms": s.mean_ms,
            "stddev_ms": s.stddev_ms, "samples": s.samples}


def _q(q) -> dict:
    return {"q1_ms": q.q1_ms, "q3_ms": q.q3_ms, "iqr_ms": q.iqr_ms, "samples": q.samples,
            "valid": q.valid}


def status_of(native_status: Status) -> str:
    """Driver status of a benchmark's native status (never 'completed' unless OK)."""
    if native_status == Status.OK:
        return "completed"
    if native_status == Status.VALIDATION_FAILED:
        return "failed_validation"
    if native_status in (Status.CUDA_UNAVAILABLE, Status.OPENMP_UNAVAILABLE):
        return "unavailable"
    if native_status == Status.OUT_OF_MEMORY:
        return "skipped_resource"
    if native_status == Status.INVALID_ARGUMENT:
        return "unsupported"
    return "failed_error"


def result_fields(r) -> dict:
    """Measured fields of a PopEvalBenchResult. Timings are kept for
    VALIDATION_FAILED (they were measured) but such records are never
    'completed'; phases with no samples are None (did not happen)."""
    measured = r.compute.samples > 0
    cuda = r.mode.is_cuda
    return {
        "native_status": r.status.name,
        "message": r.message,
        "threads_used": r.threads_used if not cuda else None,
        "block_size": r.block_size if cuda else None,
        "grid_size": r.grid_size if cuda else None,
        "resolved": r.resolved,
        "warmup_runs": r.warmup_runs,
        "timing": {
            "compute": _stats(r.compute) if measured else None,
            "h2d": _stats(r.h2d) if r.h2d.samples > 0 else None,
            "d2h": _stats(r.d2h) if r.d2h.samples > 0 else None,
            "end_to_end": _stats(r.end_to_end) if measured else None,
            "compute_quartiles": _q(r.compute_q) if measured else None,
            "end_to_end_quartiles": _q(r.end_to_end_q) if measured else None,
            "table_upload_ms": r.table_upload_ms if cuda and r.resolved.get("tables") == 1 else None,
            "setup_ms": r.setup_ms if cuda else None,
        },
        "throughput_mitems": r.throughput_mitems if r.status == Status.OK and measured else None,
        "validation": {"validated": r.validated, "valid": r.valid, "validated_runs": r.validated_runs,
                       "first_failed_run": r.first_failed_run, "exact": r.exact,
                       "max_error_ratio": r.max_error_ratio if r.validated else None},
        "resources": {"host_bytes": r.host_bytes, "device_bytes": r.device_bytes if cuda else None,
                      "h2d_bytes_per_run": r.h2d_bytes_per_run if cuda else None,
                      "regs_per_thread": r.regs_per_thread if r.regs_per_thread >= 0 else None,
                      "local_bytes": r.local_bytes if r.local_bytes >= 0 else None},
    }


# ================================================================ inputs
class CellInputs:
    """Tables, genes and reference of one (N, P, table kind); only the
    current cell is kept in memory."""

    def __init__(self, eng: NativeEngine):
        self.eng = eng
        self.key = None
        self.tables = self.genes = self.reference = None

    def get(self, cfg: Config):
        if self.key != cfg.cell:
            self.tables = self.genes = self.reference = None
            kind = PopEvalValueKind.EXACT if cfg.table_kind == "exact" else PopEvalValueKind.REALISTIC
            self.tables = self.eng.popeval_generate_tables(cfg.n_items, SEED, value_kind=kind)
            self.genes = self.eng.popeval_generate_population(self.tables, cfg.population,
                                                              kind=PopulationKind.UNIFORM,
                                                              seed=SEED + 1)
            self.reference = self.eng.popeval_reference(self.tables, self.genes)
            self.key = cfg.cell
        return self.tables, self.genes, self.reference


INPUT_DESCRIPTION = {"table_seed": SEED, "profile": "onprem", "population_kind": "uniform",
                     "population_seed": SEED + 1, "invalid_per_candidate": 0,
                     "budget_phi": 0.05, "mig_frac": 0.02}


def run_config(eng: NativeEngine, cfg: Config, inputs: CellInputs,
               bench: Optional[Callable] = None) -> dict:
    """Runs one configuration and returns its record (never raises for a
    native failure: every outcome is a terminal record)."""
    mode = PopEvalMode(cfg.mode)
    exact = cfg.table_kind == "exact"
    spec_fields = dict(cfg.spec_dict, exact_validation=1 if exact else 0)
    started = time.time()
    rec = {"config_id": cfg.config_id, "group": cfg.group, "label": cfg.label, "mode": int(mode),
           "mode_label": mode.label, "n_items": cfg.n_items, "population": cfg.population,
           "spec": cfg.spec_dict, "threads_requested": cfg.threads, "table_kind": cfg.table_kind,
           "inputs": INPUT_DESCRIPTION, "reps": cfg.reps,
           "warmup": GPU_WARMUP if mode.is_cuda else CPU_WARMUP, "started": started}

    # Resource check BEFORE any input is generated (caller buffers included).
    try:
        est = eng.popeval_memory_estimate(mode, cfg.n_items, popeval_spec(cfg.population, **spec_fields),
                                          threads=cfg.threads, include_caller_buffers=True)
    except NativeError as exc:
        rec.update(status=status_of(exc.status), native_status=exc.status.name, message=str(exc),
                   memory_estimate=None)
        return _finish(rec)
    rec["memory_estimate"] = est
    if not (est["host_ok"] and est["device_ok"]):
        rec.update(status="skipped_resource", native_status=None,
                   message=(f"memory estimate exceeds the limit: host {est['host_total']} of "
                            f"{est['host_available']} available (limit 80%), device "
                            f"{est['dev_total']} of {est['dev_available']} free (limit 90%)"))
        return _finish(rec)

    tables, genes, reference = inputs.get(cfg)
    run = bench or eng.popeval_benchmark
    r = run(mode, tables, genes, popeval_spec(cfg.population, **spec_fields), repetitions=cfg.reps,
            warmup_runs=rec["warmup"], threads=cfg.threads, validate=True, reference=reference)
    rec.update(status=status_of(r.status), **result_fields(r))
    return _finish(rec)


def _finish(rec: dict) -> dict:
    rec["finished"] = time.time()
    rec["duration_s"] = rec["finished"] - rec["started"]
    return rec


# ============================================================ persistence
def _write_json_atomic(path: Path, obj) -> None:
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True, default=str)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load_records(out_dir: Path) -> list[dict]:
    path = Path(out_dir) / "results.jsonl"
    if not path.is_file():
        return []
    recs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                recs.append(json.loads(line))
            except json.JSONDecodeError:
                break          # a torn last line from an interrupted write
    return recs


def _append_record(out_dir: Path, rec: dict) -> None:
    with open(Path(out_dir) / "results.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, sort_keys=True, default=str) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _rewrite_records(out_dir: Path, recs: list[dict]) -> None:
    """Drops a torn trailing line before appending again (resume)."""
    tmp = Path(out_dir) / "results.jsonl.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for rec in recs:
            f.write(json.dumps(rec, sort_keys=True, default=str) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, Path(out_dir) / "results.jsonl")


def group_state(planned: list[Config], recs: list[dict], groups: Iterable[str]) -> dict:
    by_id = {r["config_id"]: r for r in recs}
    state = {}
    for g in groups:
        cfgs = [c for c in planned if c.group == g]
        counts: dict = {}
        missing = []
        for c in cfgs:
            r = by_id.get(c.config_id)
            if r is None:
                missing.append(c.config_id)
            else:
                counts[r["status"]] = counts.get(r["status"], 0) + 1
        state[g] = {"total": len(cfgs), "counts": counts, "missing": missing,
                    "state": "complete" if cfgs and not missing else "incomplete"}
    return state


# ================================================================== runner
@dataclass
class Plan:
    """What a run executes. kind: smoke | full | groups | custom."""
    kind: str
    groups: list
    reps: int
    e2_threads: Optional[list] = None
    custom: Optional[list] = None          # list[Config] for kind == "custom" (tests)

    def request(self) -> dict:
        req = {"kind": self.kind, "groups": list(self.groups), "reps": self.reps,
               "e2_threads": self.e2_threads}
        if self.kind == "custom":
            req["configs"] = [{"key": c.key(), **asdict(c)} for c in self.custom]
        return req


def plan_from_request(req: dict) -> Plan:
    custom = None
    if req["kind"] == "custom":
        custom = []
        for c in req["configs"]:
            d = {k: v for k, v in c.items() if k != "key"}
            d["spec"] = tuple(tuple(x) for x in d["spec"])
            custom.append(Config(**d))
    return Plan(req["kind"], req["groups"], req["reps"], req.get("e2_threads"), custom)


def default_out_dir(plan: Plan) -> Path:
    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    run_id = f"{stamp}-{plan.kind}-{uuid.uuid4().hex[:6]}"
    return RESULTS_DIR / ("smoke" if plan.kind == "smoke" else "runs") / run_id


class ResumeRefused(RuntimeError):
    pass


class Driver:
    def __init__(self, eng: NativeEngine, plan: Plan, out_dir: Path, *, log=print,
                 bench: Optional[Callable] = None, stop_after: Optional[int] = None):
        self.eng = eng
        self.plan = plan
        self.out = Path(out_dir)
        self.log = log
        self.bench = bench
        self.stop_after = stop_after       # tests: simulate an interruption
        self.records: list[dict] = []
        self.manifest: dict = {}

    # -- planning ------------------------------------------------------
    def base_configs(self) -> list[Config]:
        p = self.plan
        if p.kind == "custom":
            return list(p.custom)
        if p.kind == "smoke":
            return smoke_matrix(p.e2_threads)
        return matrix(p.groups, p.reps, None, p.e2_threads)

    def needs_s5(self) -> bool:
        return self.plan.kind in ("full", "groups") and any(g in self.plan.groups for g in ("E3a", "E3b"))

    def full_configs(self) -> list[Config]:
        cfgs = self.base_configs()
        s5 = self.manifest.get("s5_tile")
        if self.needs_s5() and s5 is not None:
            extra = [c for c in matrix(self.plan.groups, self.plan.reps, s5, self.plan.e2_threads)
                     if c.config_id not in {x.config_id for x in cfgs}]
            cfgs += extra
        return cfgs

    # -- manifest --------------------------------------------------------
    def _save_manifest(self, status: Optional[str] = None) -> None:
        cfgs = self.full_configs()
        groups = ["smoke"] if self.plan.kind == "smoke" else (
            sorted({c.group for c in cfgs}) if self.plan.kind == "custom" else list(self.plan.groups))
        st = group_state(cfgs, self.records, groups)
        if self.needs_s5() and self.manifest.get("s5_tile") is None:
            for g in ("E3a", "E3b"):
                if g in st:
                    st[g]["state"] = "incomplete"
                    st[g]["note"] = "S5 tile not decided yet"
        self.manifest["groups"] = st
        self.manifest["planned_configs"] = len(cfgs)
        self.manifest["records"] = len(self.records)
        self.manifest["updated"] = time.time()
        all_complete = all(v["state"] == "complete" for v in st.values())
        self.manifest["status"] = status or ("complete" if all_complete else "incomplete")
        _write_json_atomic(self.out / "manifest.json", self.manifest)

    def _new_manifest(self) -> None:
        env = environment(self.eng)
        req = self.plan.request()
        self.manifest = {
            "run_id": self.out.name, "kind": self.plan.kind, "request": req,
            "matrix_hash": matrix_hash(req), "created": time.time(), "environment": env,
            "dirty_tree": env["git"]["dirty"], "s5_tile": None, "s5_evidence": None,
            "seeds": {"tables": SEED, "population": SEED + 1},
            "warmup": {"cpu": CPU_WARMUP, "gpu": GPU_WARMUP},
            "results_tag": "smoke-correctness" if self.plan.kind == "smoke" else "performance",
        }

    def resume_check(self, old: dict) -> None:
        env_git = git_info()
        problems = []
        if old["environment"]["git"]["commit"] != env_git["commit"]:
            problems.append(f"git commit {old['environment']['git']['commit']} != {env_git['commit']}")
        if old["environment"]["build"] != self.eng.build_info():
            problems.append("native build (PclBuildInfo) differs")
        if matrix_hash(old["request"]) != old["matrix_hash"]:
            problems.append("matrix hash differs")
        if problems:
            raise ResumeRefused("resume refused: " + "; ".join(problems))

    # -- execution -------------------------------------------------------
    def _done(self) -> set:
        return {r["config_id"] for r in self.records if r.get("status") in TERMINAL}

    def _execute(self, cfgs: list[Config], inputs: CellInputs) -> bool:
        """Runs the configurations without a terminal record. False if stopped."""
        done = self._done()
        todo = [c for c in cfgs if c.config_id not in done]
        todo.sort(key=lambda c: (c.cell, c.group))          # reuse each cell's inputs
        for c in todo:
            if self.stop_after is not None and self.stop_after <= 0:
                return False
            self.log(f"[{c.group}] {c.label}  N={c.n_items} P={c.population} ...")
            rec = run_config(self.eng, c, inputs, self.bench)
            rec["run_id"] = self.out.name
            rec["dirty_tree"] = self.manifest.get("dirty_tree")
            rec["results_tag"] = self.manifest.get("results_tag")
            _append_record(self.out, rec)
            self.records.append(rec)
            self._save_manifest()
            med = (rec.get("timing") or {}).get("compute") or {}
            self.log(f"    -> {rec['status']}"
                     + (f"  compute {med.get('median_ms'):.3f} ms" if med else "")
                     + ("" if rec["status"] == "completed" else f"  ({rec.get('message')})"))
            if self.stop_after is not None:
                self.stop_after -= 1
        return True

    def _decide_s5(self, inputs: CellInputs) -> bool:
        if self.manifest.get("s5_tile") is not None:
            return True
        probes = s5_probe_configs(self.plan.reps)
        if not self._execute(probes, inputs):
            return False
        by_id = {r["config_id"]: r for r in self.records}
        timed = []
        for c in probes:
            r = by_id[c.config_id]
            if r["status"] == "completed":
                timed.append((r["timing"]["compute"]["median_ms"], c.spec_dict["cand_tile"], c.config_id))
        if not timed:
            self.manifest["s5_evidence"] = {"error": "no completed S5 probe; S5, S6 and E3b not run",
                                            "probes": [c.config_id for c in probes]}
            self._save_manifest()
            return True
        best = min(timed)
        self.manifest["s5_tile"] = best[1]
        self.manifest["s5_evidence"] = {"rule": "lower median compute of E3c (T, block 256), T in {2, 4}",
                                        "candidates": [{"tile": t, "compute_median_ms": m, "config_id": i}
                                                       for m, t, i in timed]}
        self._save_manifest()
        return True

    def run(self, resume: bool = False) -> dict:
        self.out.mkdir(parents=True, exist_ok=True)
        if resume:
            self.manifest = json.loads((self.out / "manifest.json").read_text(encoding="utf-8"))
            self.resume_check(self.manifest)
            self.records = load_records(self.out)
            _rewrite_records(self.out, self.records)
        else:
            if (self.out / "results.jsonl").exists():
                raise FileExistsError(f"{self.out} already holds results; use --resume")
            self._new_manifest()
        self._save_manifest()
        inputs = CellInputs(self.eng)
        ok = self._execute(self.base_configs(), inputs)
        if ok and self.needs_s5():
            ok = self._decide_s5(inputs)
            if ok and self.manifest.get("s5_tile") is not None:
                ok = self._execute(self.full_configs(), inputs)
        self._save_manifest()
        export_csv(self.out)
        write_summary(self.out)
        return self.manifest


# ======================================================= export / summary
CSV_COLUMNS = ("run_id", "group", "label", "config_id", "status", "native_status", "mode_label",
               "n_items", "population", "table_kind", "threads_requested", "threads_used", "block_size",
               "grid_size", "cand_tile", "layout", "gene_bytes", "tables", "block_reduce", "final_reduce",
               "omp_strategy", "omp_schedule", "reps", "compute_median_ms", "compute_min_ms",
               "compute_stddev_ms", "compute_samples", "compute_q1_ms", "compute_q3_ms", "h2d_median_ms",
               "d2h_median_ms", "end_to_end_median_ms", "table_upload_ms", "throughput_mitems",
               "valid", "validated_runs", "first_failed_run", "exact", "max_error_ratio",
               "host_bytes", "device_bytes", "h2d_bytes_per_run", "regs_per_thread", "local_bytes",
               "dirty_tree", "message")


def flat_row(r: dict) -> dict:
    t = r.get("timing") or {}
    comp = t.get("compute") or {}
    q = t.get("compute_quartiles") or {}
    v = r.get("validation") or {}
    res = r.get("resources") or {}
    resolved = r.get("resolved") or {}
    row = {k: r.get(k) for k in ("run_id", "group", "label", "config_id", "status", "native_status",
                                 "mode_label", "n_items", "population", "table_kind",
                                 "threads_requested", "threads_used", "block_size", "grid_size",
                                 "reps", "throughput_mitems", "dirty_tree", "message")}
    for k in ("cand_tile", "layout", "gene_bytes", "tables", "block_reduce", "final_reduce",
              "omp_strategy", "omp_schedule"):
        row[k] = resolved.get(k)
    row.update(compute_median_ms=comp.get("median_ms"), compute_min_ms=comp.get("min_ms"),
               compute_stddev_ms=comp.get("stddev_ms"), compute_samples=comp.get("samples"),
               compute_q1_ms=q.get("q1_ms") if q.get("valid") else None,
               compute_q3_ms=q.get("q3_ms") if q.get("valid") else None,
               h2d_median_ms=(t.get("h2d") or {}).get("median_ms"),
               d2h_median_ms=(t.get("d2h") or {}).get("median_ms"),
               end_to_end_median_ms=(t.get("end_to_end") or {}).get("median_ms"),
               table_upload_ms=t.get("table_upload_ms"), valid=v.get("valid"),
               validated_runs=v.get("validated_runs"), first_failed_run=v.get("first_failed_run"),
               exact=v.get("exact"), max_error_ratio=v.get("max_error_ratio"),
               host_bytes=res.get("host_bytes"), device_bytes=res.get("device_bytes"),
               h2d_bytes_per_run=res.get("h2d_bytes_per_run"),
               regs_per_thread=res.get("regs_per_thread"), local_bytes=res.get("local_bytes"))
    return row


def export_csv(out_dir: Path, dest: Optional[Path] = None) -> Path:
    dest = Path(dest) if dest else Path(out_dir) / "results.csv"
    tmp = dest.with_name(dest.name + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        w.writeheader()
        for r in load_records(out_dir):
            w.writerow({k: ("" if v is None else v) for k, v in flat_row(r).items()})
    os.replace(tmp, dest)
    return dest


def summarize_records(recs: list[dict]) -> dict:
    """Per group: one row per configuration. Speedups (vs the completed
    sequential record of the same cell and group) only between completed
    records; failed / skipped records carry no performance numbers."""
    out: dict = {}
    seq = {}
    for r in recs:
        if r["mode"] == 0 and r["status"] == "completed":
            seq[(r["group"], r["n_items"], r["population"], r["table_kind"])] = \
                r["timing"]["compute"]["median_ms"]
    for r in recs:
        row = flat_row(r)
        ok = r["status"] == "completed"
        base = seq.get((r["group"], r["n_items"], r["population"], r["table_kind"]))
        if not ok:
            for k in ("compute_median_ms", "end_to_end_median_ms", "throughput_mitems"):
                row[k] = row[k] if r["status"] == "failed_validation" else None
            row["speedup"] = row["kernel_speedup"] = row["efficiency"] = None
        else:
            e2e = row["end_to_end_median_ms"]
            row["speedup"] = base / e2e if base and e2e else None
            row["kernel_speedup"] = (base / row["compute_median_ms"]
                                     if base and row["compute_median_ms"] and r["mode"] >= 2 else None)
            row["efficiency"] = (row["speedup"] / r["threads_used"]
                                 if row["speedup"] and r["mode"] == 1 and r.get("threads_used") else None)
            row["transfer_share"] = (1.0 - row["compute_median_ms"] / e2e
                                     if r["mode"] >= 2 and e2e else None)
        out.setdefault(r["group"], []).append(row)
    return out


def write_summary(out_dir: Path) -> Path:
    recs = load_records(out_dir)
    manifest = json.loads((Path(out_dir) / "manifest.json").read_text(encoding="utf-8"))
    summary = {"run_id": manifest.get("run_id"), "status": manifest.get("status"),
               "dirty_tree": manifest.get("dirty_tree"), "s5_tile": manifest.get("s5_tile"),
               "groups": manifest.get("groups"), "rows": summarize_records(recs)}
    path = Path(out_dir) / "summary.json"
    _write_json_atomic(path, summary)
    return path


# =================================================================== dry run
RATE_MITEMS = {0: 140.0, 1: 1400.0, 2: 1000.0, 3: 4500.0}   # Phase 5 measurements (N1e6/P64)


def dry_run(eng: NativeEngine, plan: Plan, log=print) -> dict:
    """Prints the matrix, per-configuration memory estimates and a rough time
    estimate (Phase 5 throughput at N1e6/P64; real times differ by cell)."""
    cfgs = Driver(eng, plan, Path(".")).base_configs()
    s5_note = ""
    if plan.kind in ("full", "groups") and any(g in plan.groups for g in ("E3a", "E3b")):
        extra = [c for c in matrix(plan.groups, plan.reps, 2, plan.e2_threads)
                 if c.config_id not in {x.config_id for x in cfgs}]
        cfgs = cfgs + extra
        s5_note = " (E3a S5/S6 and E3b shown with T=2; the run decides T from E3c)"
    total_s = 0.0
    rows = []
    for c in cfgs:
        mode = PopEvalMode(c.mode)
        try:
            est = eng.popeval_memory_estimate(mode, c.n_items, popeval_spec(c.population, **c.spec_dict),
                                              threads=c.threads, include_caller_buffers=True)
            fits = est["host_ok"] and est["device_ok"]
            mem = f"host {est['host_total'] / 1e6:9.1f} MB  dev {est['dev_total'] / 1e6:8.1f} MB"
        except NativeError as exc:
            fits, mem, est = False, exc.status.name, None
        runs = c.reps + (GPU_WARMUP if mode.is_cuda else CPU_WARMUP)
        sec = runs * c.population * c.n_items / (RATE_MITEMS[c.mode] * 1e6) + (0.5 if mode.is_cuda else 0)
        total_s += sec
        rows.append({"group": c.group, "label": c.label, "n_items": c.n_items, "population": c.population,
                     "fits": fits, "estimate": est, "seconds": sec, "config_id": c.config_id})
        log(f"{c.group:<5} {c.label:<34} N={c.n_items:>8} P={c.population:>5}  {mem}  "
            f"{'ok' if fits else 'SKIP'}  ~{sec:6.1f} s")
    counts: dict = {}
    for c in cfgs:
        counts[c.group] = counts.get(c.group, 0) + 1
    log(f"\n{len(cfgs)} configurations {counts}{s5_note}; rough time ~{total_s / 60:.1f} min "
        f"(+ input generation and references)")
    return {"configs": rows, "counts": counts, "seconds": total_s}


# ======================================================================= CLI
def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Workload 6 experiment driver")
    what = p.add_mutually_exclusive_group(required=True)
    what.add_argument("--smoke", action="store_true", help="correctness smoke test (exact tables)")
    what.add_argument("--full", action="store_true", help="every group E1-E4")
    what.add_argument("--group", nargs="+", choices=GROUPS, help="selected groups")
    what.add_argument("--resume", metavar="DIR", help="continue an interrupted run")
    what.add_argument("--export-csv", metavar="DIR", help="(re)write results.csv and summary.json")
    p.add_argument("--out", metavar="DIR", help="output directory (default results/popeval/...)")
    p.add_argument("--reps", type=int, default=None, help=f"repetitions (default {FULL_REPS}; smoke {SMOKE_REPS})")
    p.add_argument("--dry-run", action="store_true", help="print the matrix, estimates and time; run nothing")
    args = p.parse_args(argv)

    if args.export_csv:
        print(export_csv(Path(args.export_csv)))
        print(write_summary(Path(args.export_csv)))
        return 0
    eng = load()
    if args.resume:
        out = Path(args.resume)
        manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        plan = plan_from_request(manifest["request"])
        try:
            m = Driver(eng, plan, out).run(resume=True)
        except ResumeRefused as exc:
            print(exc, file=sys.stderr)
            return 3
    else:
        if args.smoke:
            plan = Plan("smoke", ["smoke"], args.reps or SMOKE_REPS)
        else:
            plan = Plan("full" if args.full else "groups", list(GROUPS) if args.full else args.group,
                        args.reps or FULL_REPS)
        if args.reps is not None and args.reps < 1:
            p.error("--reps must be >= 1")
        if args.dry_run:
            dry_run(eng, plan)
            return 0
        out = Path(args.out) if args.out else default_out_dir(plan)
        m = Driver(eng, plan, out).run()
    print(f"\nrun {m['run_id']}: {m['status']}  ({out})")
    for g, st in m["groups"].items():
        print(f"  {g:<6} {st['state']:<10} {st['counts']}  missing {len(st['missing'])}")
    if m.get("s5_tile") is not None:
        print(f"  S5 tile: T={m['s5_tile']}")
    if m.get("dirty_tree"):
        print("  WARNING: results come from a dirty working tree")
    return 0 if m["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
