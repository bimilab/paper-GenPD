#!/usr/bin/env python3
"""Analyze temporal rollout behavior from existing benchmark summary CSVs."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from statistics import mean, stdev
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from make_paper_artifacts import MAX_STEPS, SummaryRow, _group_rows, load_summary_rows  # noqa: E402
from make_paper_artifacts import discover_summary_csvs  # noqa: E402


UNSTABLE_CV_THRESHOLD = 0.25
UNSTABLE_STEP_STD_THRESHOLD = 10.0
MONOTONIC_TOLERANCE = 0.5
T_CRITICAL_95 = {
    1: 12.706,
    2: 4.303,
    3: 3.182,
    4: 2.776,
    5: 2.571,
    6: 2.447,
    7: 2.365,
    8: 2.306,
    9: 2.262,
    10: 2.228,
    11: 2.201,
    12: 2.179,
    13: 2.160,
    14: 2.145,
    15: 2.131,
    16: 2.120,
    17: 2.110,
    18: 2.101,
    19: 2.093,
    20: 2.086,
    21: 2.080,
    22: 2.074,
    23: 2.069,
    24: 2.064,
    25: 2.060,
    26: 2.056,
    27: 2.052,
    28: 2.048,
    29: 2.045,
    30: 2.042,
}
BEHAVIOR_LABELS = {
    "non_monotonic": "Non-monotonic error",
    "monotonic_increasing_error": "Increasing temporal drift",
    "unstable": "High variance / unstable",
    "decreasing_error": "Decreasing error",
}


def _std(values: list[float]) -> float:
    """Return sample std, using zero for singletons."""
    return stdev(values) if len(values) > 1 else 0.0


def _ci95_half_width(values: list[float]) -> float:
    """Return two-sided 95% t confidence interval half-width."""
    count = len(values)
    if count <= 1:
        return 0.0
    t_critical = T_CRITICAL_95.get(count - 1, 1.96)
    return t_critical * _std(values) / (count ** 0.5)


def _coefficient_of_variation(mean_value: float, std_value: float) -> float:
    """Compute coefficient of variation with zero guard."""
    return std_value / mean_value if mean_value else 0.0


def _slope(values: list[float]) -> float:
    """Fit a simple least-squares slope over prediction steps 1..N."""
    xs = list(range(1, len(values) + 1))
    x_mean = mean(xs)
    y_mean = mean(values)
    denominator = sum((x - x_mean) ** 2 for x in xs)
    if denominator == 0:
        return 0.0
    return sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, values)) / denominator


def _trend_class(values: list[float]) -> str:
    """Classify the shape of the mean temporal MAD curve."""
    diffs = [values[index + 1] - values[index] for index in range(len(values) - 1)]
    if all(diff >= -MONOTONIC_TOLERANCE for diff in diffs) and any(diff > MONOTONIC_TOLERANCE for diff in diffs):
        return "monotonic_increasing_error"
    if all(diff <= MONOTONIC_TOLERANCE for diff in diffs) and any(diff < -MONOTONIC_TOLERANCE for diff in diffs):
        return "decreasing_error"
    return "non_monotonic"


def _behavior_class(mean_curve: list[float], aggregate_cv: float, mean_step_std: float) -> str:
    """Classify model behavior from curve shape and variance."""
    if aggregate_cv >= UNSTABLE_CV_THRESHOLD or mean_step_std >= UNSTABLE_STEP_STD_THRESHOLD:
        return "unstable"
    return _trend_class(mean_curve)


def _interpret(row: dict[str, Any]) -> str:
    """Create a concise human-readable behavior note."""
    model = row["model"]
    resolution = row["resolution"]
    behavior = row["behavior_class"]
    drift = row["late_minus_early"]

    if behavior == "unstable":
        return (
            f"{model} at {resolution} shows high variance / unstable behavior "
            f"(MAD CV={row['aggregate_mad_cv']:.2f}, mean step std={row['mean_step_mad_std']:.2f})."
        )
    if behavior == "monotonic_increasing_error":
        return f"{model} at {resolution} shows increasing temporal drift (late-early={drift:.2f})."
    if behavior == "decreasing_error":
        return f"{model} at {resolution} shows decreasing error over the rollout (late-early={drift:.2f})."
    peak_step = max(range(1, MAX_STEPS + 1), key=lambda step: row[f"mad_step_{step}_mean"])
    return f"{model} at {resolution} shows non-monotonic error with peak error near step {peak_step}."


def _behavior_label(value: str) -> str:
    """Return a paper-facing behavior label."""
    return BEHAVIOR_LABELS.get(value, value.replace("_", " ").title())


def analyze_rows(rows: list[SummaryRow]) -> list[dict[str, Any]]:
    """Compute temporal behavior and stability metrics by model/resolution."""
    analyses: list[dict[str, Any]] = []
    for (model_name, resolution), group in sorted(_group_rows(rows).items()):
        aggregate_values = [row.aggregate_rollout_mad for row in group]
        aggregate_mean = mean(aggregate_values)
        aggregate_std = _std(aggregate_values)
        aggregate_ci95 = _ci95_half_width(aggregate_values)
        step_means = [mean(row.step_mads[index] for row in group) for index in range(MAX_STEPS)]
        step_stds = [_std([row.step_mads[index] for row in group]) for index in range(MAX_STEPS)]
        step_ci95s = [_ci95_half_width([row.step_mads[index] for row in group]) for index in range(MAX_STEPS)]
        early_error = mean(step_means[:2])
        late_error = mean(step_means[-2:])
        mean_step_std = mean(step_stds)
        aggregate_cv = _coefficient_of_variation(aggregate_mean, aggregate_std)
        behavior_class = _behavior_class(step_means, aggregate_cv, mean_step_std)

        row: dict[str, Any] = {
            "model": model_name,
            "resolution": resolution,
            "n": len(group),
            "aggregate_mad_mean": aggregate_mean,
            "aggregate_mad_std": aggregate_std,
            "aggregate_mad_ci95_half_width": aggregate_ci95,
            "aggregate_mad_ci95_low": aggregate_mean - aggregate_ci95,
            "aggregate_mad_ci95_high": aggregate_mean + aggregate_ci95,
            "aggregate_mad_cv": aggregate_cv,
            "temporal_slope": _slope(step_means),
            "early_error_step_1_2": early_error,
            "late_error_step_7_8": late_error,
            "late_minus_early": late_error - early_error,
            "mean_step_mad_std": mean_step_std,
            "max_step_mad_std": max(step_stds),
            "curve_shape": _trend_class(step_means),
            "behavior_class": behavior_class,
        }
        for step, value in enumerate(step_means, start=1):
            row[f"mad_step_{step}_mean"] = value
        for step, value in enumerate(step_stds, start=1):
            row[f"mad_step_{step}_std"] = value
        for step, value in enumerate(step_ci95s, start=1):
            row[f"mad_step_{step}_ci95_half_width"] = value
        row["interpretation"] = _interpret(row)
        row["behavior_label"] = _behavior_label(behavior_class)
        analyses.append(row)
    return analyses


def write_analysis_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write analysis rows to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "model",
        "resolution",
        "n",
        "aggregate_mad_mean",
        "aggregate_mad_std",
        "aggregate_mad_ci95_half_width",
        "aggregate_mad_ci95_low",
        "aggregate_mad_ci95_high",
        "aggregate_mad_cv",
        "temporal_slope",
        "early_error_step_1_2",
        "late_error_step_7_8",
        "late_minus_early",
        "mean_step_mad_std",
        "max_step_mad_std",
        "curve_shape",
        "behavior_class",
        "behavior_label",
        *[f"mad_step_{step}_mean" for step in range(1, MAX_STEPS + 1)],
        *[f"mad_step_{step}_std" for step in range(1, MAX_STEPS + 1)],
        *[f"mad_step_{step}_ci95_half_width" for step in range(1, MAX_STEPS + 1)],
        "interpretation",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_analysis_latex(path: Path, rows: list[dict[str, Any]]) -> str:
    """Write a compact LaTeX table for temporal behavior metrics."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        r"\begin{tabular}{llrrrrl}",
        r"\toprule",
        r"Model & Resolution & Slope & Early MAD & Late MAD & Late--Early & Behavior \\",
        r"\midrule",
    ]
    for row in rows:
        behavior = str(row["behavior_label"])
        lines.append(
            f"{row['model']} & {row['resolution']} & "
            f"{row['temporal_slope']:.2f} & "
            f"{row['early_error_step_1_2']:.2f} & "
            f"{row['late_error_step_7_8']:.2f} & "
            f"{row['late_minus_early']:.2f} & "
            f"{behavior} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    table = "\n".join(lines)
    path.write_text(table, encoding="utf-8")
    return table


def build_parser() -> argparse.ArgumentParser:
    """Build CLI parser."""
    parser = argparse.ArgumentParser(description="Analyze temporal behavior from benchmark summary CSV files.")
    parser.add_argument(
        "summary_csv",
        nargs="*",
        help="Optional summary.csv files. If omitted, scan timestamp folders under --results-root.",
    )
    parser.add_argument("--results-root", default="results", help="Results root to scan when no summary CSVs are given.")
    parser.add_argument("--tables-dir", default="outputs/tables", help="Directory for CSV/LaTeX analysis tables.")
    return parser


def main() -> None:
    """CLI entry point."""
    args = build_parser().parse_args()
    summary_paths = [Path(path) for path in args.summary_csv] if args.summary_csv else discover_summary_csvs(args.results_root)
    if not summary_paths:
        raise SystemExit(f"No summary.csv files found under {args.results_root}.")
    rows = load_summary_rows(summary_paths)
    if not rows:
        raise SystemExit("No successful rows with complete per-step MAD data were found.")

    analyses = analyze_rows(rows)
    tables_dir = Path(args.tables_dir)
    csv_path = tables_dir / "analysis_summary.csv"
    tex_path = tables_dir / "analysis_summary.tex"
    write_analysis_csv(csv_path, analyses)
    table = write_analysis_latex(tex_path, analyses)

    print(f"Loaded summaries: {len(summary_paths)}")
    print(f"Loaded clip-level rows: {len(rows)}")
    print(f"Analyzed model/resolution rows: {len(analyses)}")
    print(f"Wrote: {csv_path}")
    print(f"Wrote: {tex_path}")
    print()
    print("Behavior notes:")
    for row in analyses:
        print(f"- {row['interpretation']}")
    print()
    print("LaTeX table preview:")
    print(table)


if __name__ == "__main__":
    main()
