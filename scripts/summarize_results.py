#!/usr/bin/env python3
"""Summarize benchmark result.json files under a results timestamp directory."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean
from typing import Any, Iterable, Optional


BASE_FIELDS = [
    "model_run_key",
    "model",
    "clip_id",
    "clip_resolution",
    "status",
    "aggregate_rollout_mad",
    "rollout_sec_per_frame",
    "max_vram_gb",
    "result_json",
    "run_dir",
    "output_video",
    "side_by_side_video",
    "side_by_side_grid",
    "difference_video",
    "difference_grid",
]
DEFAULT_MAX_STEPS = 8


def _as_float(value: Any) -> Optional[float]:
    """Convert numeric-like values to float, preserving missing values."""
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _extract_step_mads(result: dict[str, Any], max_steps: int) -> list[Optional[float]]:
    """Extract per-step MAD from either supported result representation."""
    step_values: list[Optional[float]] = [None] * max_steps
    by_step = result.get("mean_absolute_difference_by_step")
    if isinstance(by_step, list):
        for item in by_step:
            if not isinstance(item, dict):
                continue
            step = int(item.get("prediction_step", 0))
            if 1 <= step <= max_steps:
                step_values[step - 1] = _as_float(item.get("mad"))

    per_frame = result.get("mean_absolute_difference_per_frame")
    if isinstance(per_frame, list):
        for index, value in enumerate(per_frame[:max_steps]):
            if step_values[index] is None:
                step_values[index] = _as_float(value)

    return step_values


def _flatten_result(result_path: Path, max_steps: int) -> dict[str, Any]:
    """Load one result.json and flatten it into a CSV-friendly row."""
    result = json.loads(result_path.read_text(encoding="utf-8"))
    comparison_outputs = result.get("comparison_outputs") or {}
    row = {
        "model_run_key": result.get("model_run_key", result_path.parents[1].name),
        "model": result.get("model"),
        "clip_id": result.get("clip_id", result_path.parent.name),
        "clip_resolution": result.get("clip_resolution"),
        "status": result.get("status"),
        "aggregate_rollout_mad": _as_float(
            result.get("aggregate_rollout_mad", result.get("rollout_mean_absolute_difference"))
        ),
        "rollout_sec_per_frame": _as_float(result.get("rollout_sec_per_frame")),
        "max_vram_gb": _as_float(result.get("max_vram_gb")),
        "result_json": str(result_path),
        "run_dir": result.get("run_dir", str(result_path.parent)),
        "output_video": result.get("output_video"),
        "side_by_side_video": comparison_outputs.get("side_by_side_video"),
        "side_by_side_grid": comparison_outputs.get("side_by_side_grid"),
        "difference_video": comparison_outputs.get("difference_video"),
        "difference_grid": comparison_outputs.get("difference_grid"),
    }

    for index, value in enumerate(_extract_step_mads(result, max_steps), start=1):
        row[f"mad_step_{index}"] = value
    return row


def _numeric_values(rows: Iterable[dict[str, Any]], field: str, *, success_only: bool = True) -> list[float]:
    """Collect numeric field values from summary rows."""
    values: list[float] = []
    for row in rows:
        if success_only and row.get("status") != "success":
            continue
        value = _as_float(row.get(field))
        if value is not None:
            values.append(value)
    return values


def summarize_results(results_root: str | Path, *, max_steps: int = DEFAULT_MAX_STEPS) -> dict[str, Any]:
    """Scan a results directory and write summary.csv plus summary.json."""
    root = Path(results_root).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"Results root not found: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Results root is not a directory: {root}")

    result_paths = sorted(path for path in root.rglob("result.json") if path.is_file())
    rows = [_flatten_result(path, max_steps) for path in result_paths]
    fieldnames = BASE_FIELDS + [f"mad_step_{index}" for index in range(1, max_steps + 1)]

    csv_path = root / "summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    success_count = sum(row.get("status") == "success" for row in rows)
    aggregate_mads = _numeric_values(rows, "aggregate_rollout_mad")
    sec_per_frame = _numeric_values(rows, "rollout_sec_per_frame")
    max_vram_values = _numeric_values(rows, "max_vram_gb")
    report = {
        "results_root": str(root),
        "total_result_files": len(rows),
        "successful_runs": success_count,
        "failed_runs": len(rows) - success_count,
        "mean_aggregate_rollout_mad": mean(aggregate_mads) if aggregate_mads else None,
        "mean_rollout_sec_per_frame": mean(sec_per_frame) if sec_per_frame else None,
        "max_vram_gb": max(max_vram_values) if max_vram_values else None,
        "summary_csv": str(csv_path),
        "summary_json": str(root / "summary.json"),
        "rows": rows,
    }

    json_path = root / "summary.json"
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return report


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    parser = argparse.ArgumentParser(description="Summarize benchmark result.json files.")
    parser.add_argument("results_root", help="Results timestamp directory, e.g. results/20260420_003108")
    parser.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS, help="Number of MAD step columns to emit.")
    return parser


def _fmt(value: Any, digits: int = 4) -> str:
    """Format report values for terminal output."""
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def main() -> None:
    """CLI entry point."""
    args = build_parser().parse_args()
    report = summarize_results(args.results_root, max_steps=args.max_steps)
    print(f"Results root: {report['results_root']}")
    print(f"Result files: {report['total_result_files']}")
    print(f"Successful runs: {report['successful_runs']}")
    print(f"Failed runs: {report['failed_runs']}")
    print(f"Mean aggregate MAD: {_fmt(report['mean_aggregate_rollout_mad'])}")
    print(f"Mean rollout sec/frame: {_fmt(report['mean_rollout_sec_per_frame'])}")
    print(f"Max VRAM GB: {_fmt(report['max_vram_gb'])}")
    print(f"Wrote CSV: {report['summary_csv']}")
    print(f"Wrote JSON: {report['summary_json']}")


if __name__ == "__main__":
    main()
