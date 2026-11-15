"""Post-hoc analysis for a completed v2 experiment folder.

Recomputes analysis/ (metric agreement, material detection, combined per-row,
report) from the saved per-row CSVs — without re-running any judge.

Usage:
    python post_analysis.py results/v2/<timestamp>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from run_v2_experiment import (  # noqa: E402
    ARM_METRIC_MAP, METRIC_COLUMNS, analyze, material_detection,
)

ROWS_ARE_MISSING = object()


def main() -> None:
    run_dir = Path(sys.argv[1]).resolve()
    analysis_dir = run_dir / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)

    gold_path = next((run_dir / "inputs").glob("*_gold*.csv"))
    gold = pd.read_csv(gold_path, encoding="utf-8-sig").set_index("row_id")
    data_path = next((run_dir / "inputs").glob("*.csv"))
    data = pd.read_csv(data_path, encoding="utf-8-sig")
    from evaluation_policy import parse_context_chunks
    rows_by_id = {
        i: {"adi_chunks": parse_context_chunks(
            row.get("adi_chunks"), row.get("Content Retrieved by ADI"))}
        for i, row in enumerate(data.to_dict(orient="records"))
    }

    frames: dict[str, list[pd.DataFrame]] = {}
    calls_all: dict[str, list[dict]] = {}
    for arm_dir in sorted(run_dir.iterdir()):
        if not arm_dir.is_dir() or not (arm_dir / "run1").exists():
            continue
        arm_label = arm_dir.name
        for run_dir_inner in sorted(arm_dir.glob("run*")):
            per_row = pd.read_csv(run_dir_inner / "per_row.csv", encoding="utf-8-sig")
            if "row_id" in per_row.columns:
                per_row = per_row.set_index("row_id")
            frames.setdefault(arm_label, []).append(per_row)
            calls_path = run_dir_inner / "calls.csv"
            if calls_path.exists():
                calls_all[arm_label] = calls_all.get(arm_label, [])
                calls_all[arm_label].append(calls_path)

    summary = analyze(gold, frames, rows_by_id)
    summary.to_csv(analysis_dir / "metric_agreement.csv", index=False)
    material = material_detection(frames, gold)
    if not material.empty:
        material.to_csv(analysis_dir / "material_detection.csv", index=False)

    combined = pd.DataFrame(index=gold.index)
    combined["scenario"] = gold["scenario"]
    combined["session_id"] = gold["session_id"]
    for arm_label, frame_list in frames.items():
        normalized = []
        for frame in frame_list:
            work = frame.reset_index()
            if "row_id" not in work.columns:
                if "index" in work.columns:
                    work["row_id"] = work["index"]
                    work = work.drop(columns=["index"])
                else:
                    work["row_id"] = work.index
            normalized.append(work)
        concat = pd.concat(normalized)
        numeric_cols = [c for c in concat.columns
                        if c != "row_id" and pd.api.types.is_numeric_dtype(concat[c])]
        mean = concat.groupby("row_id")[numeric_cols].mean()
        for metric in METRIC_COLUMNS:
            if metric in mean.columns:
                combined[f"{arm_label}.{metric}"] = mean[metric]
    combined.to_csv(analysis_dir / "combined_per_row.csv", index_label="row_id")

    # Error summary from saved calls
    error_rows = []
    for arm_label, call_paths in calls_all.items():
        frames_all = []
        for path in call_paths:
            frames_all.append(pd.read_csv(path, encoding="utf-8-sig"))
        if not frames_all:
            continue
        calls = pd.concat(frames_all, ignore_index=True)
        n_errors = int((calls.get("error").fillna("") != "").sum()) if "error" in calls.columns else 0
        error_rows.append({"arm": arm_label, "calls": int(len(calls)), "errors": n_errors})

    report_parts = [
        f"post-analysis for {run_dir.name}",
        f"gold={gold_path.name}, arms={sorted(frames.keys())}",
        "",
        summary.round(3).to_string(index=False),
        "",
    ]
    if not material.empty:
        report_parts.append(material.round(3).to_string(index=False))
    if error_rows:
        report_parts.append("\n" + pd.DataFrame(error_rows).to_string(index=False))
    (analysis_dir / "report.txt").write_text("\n".join(report_parts), encoding="utf-8")
    print("\n".join(report_parts))


if __name__ == "__main__":
    main()
