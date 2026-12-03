"""Workload 6 experiment-driver runs on disk (pure Python + pandas).

The experiment driver (engine/popeval_experiments.py) writes one directory
per run under results/popeval/{runs,smoke}/<run_id>/ with manifest.json,
results.jsonl and summary.json. This module only READS those files - it
never runs, edits or completes a driver run - and turns them into tables for
the dashboard. Records keep their driver status; only "completed" records
carry performance numbers into charts.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import pandas as pd

from engine import popeval_experiments as px

RESULTS_ROOT = px.RESULTS_DIR

STAGES = ("S0", "S1", "S2", "S3", "S4", "S5", "S6")


def list_runs(root: Path = RESULTS_ROOT) -> list[dict]:
    """Driver runs (newest first): id, kind, status, groups, counts, path."""
    out = []
    for kind_dir in ("runs", "smoke"):
        base = Path(root) / kind_dir
        if not base.is_dir():
            continue
        for d in base.iterdir():
            mf = d / "manifest.json"
            if not mf.is_file():
                continue
            try:
                m = json.loads(mf.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            env = m.get("environment") or {}
            counts: dict = {}
            for st in (m.get("groups") or {}).values():
                for k, v in (st.get("counts") or {}).items():
                    counts[k] = counts.get(k, 0) + v
            out.append({
                "run_id": m.get("run_id", d.name), "kind": m.get("kind"), "status": m.get("status"),
                "groups": list((m.get("groups") or {}).keys()), "records": m.get("records", 0),
                "planned": m.get("planned_configs"), "counts": counts, "created": m.get("created"),
                "commit": ((env.get("git") or {}).get("commit") or "")[:7],
                "dirty_tree": m.get("dirty_tree"), "gpu": (env.get("gpu") or {}).get("name"),
                "s5_tile": m.get("s5_tile"), "results_tag": m.get("results_tag"), "path": str(d),
            })
    out.sort(key=lambda r: r.get("created") or 0, reverse=True)
    return out


def load_manifest(path: str) -> dict:
    return json.loads((Path(path) / "manifest.json").read_text(encoding="utf-8"))


def records(path: str) -> pd.DataFrame:
    """Flat table (driver CSV columns) of one run's records, plus the stage
    name for E3a/E3b/E3c/E4 labels. Missing values stay NaN."""
    recs = px.load_records(Path(path))
    if not recs:
        return pd.DataFrame(columns=list(px.CSV_COLUMNS) + ["stage", "transfer_share"])
    df = pd.DataFrame([px.flat_row(r) for r in recs], columns=list(px.CSV_COLUMNS))
    df["stage"] = [_stage(lbl) for lbl in df["label"]]
    comp = pd.to_numeric(df["compute_median_ms"], errors="coerce")
    e2e = pd.to_numeric(df["end_to_end_median_ms"], errors="coerce")
    ok = df["status"] == "completed"
    df["transfer_share"] = (1 - comp / e2e).where(ok & df["mode_label"].isin(["cuda_basic", "cuda_optimized"]))
    for col in ("compute_median_ms", "compute_q1_ms", "compute_q3_ms", "h2d_median_ms", "d2h_median_ms",
                "end_to_end_median_ms", "table_upload_ms", "throughput_mitems", "regs_per_thread",
                "local_bytes", "max_error_ratio", "block_size", "cand_tile", "threads_used", "n_items",
                "population", "host_bytes", "device_bytes", "tables", "layout", "gene_bytes",
                "block_reduce", "final_reduce", "omp_strategy", "omp_schedule", "grid_size"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def _stage(label: Optional[str]) -> Optional[str]:
    if not isinstance(label, str):
        return None
    head = label.split(" ")[0]
    return head if head in STAGES else None


def all_records(runs: Optional[list[dict]] = None, include_smoke: bool = False) -> pd.DataFrame:
    """Records of every (non-smoke unless asked) driver run, with run_id."""
    frames = []
    for r in runs if runs is not None else list_runs():
        if r["kind"] == "smoke" and not include_smoke:
            continue
        df = records(r["path"])
        if not df.empty:
            frames.append(df.assign(run_id=r["run_id"], dirty_tree=r["dirty_tree"]))
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def completed(df: pd.DataFrame, group: Optional[str] = None) -> pd.DataFrame:
    if df.empty:
        return df
    out = df[df["status"] == "completed"]
    return out[out["group"] == group] if group else out
