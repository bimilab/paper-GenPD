#!/usr/bin/env python3
"""Create paper-ready figures and LaTeX tables from benchmark summary CSVs."""

from __future__ import annotations

import argparse
import ast
import csv
import json
import math
import os
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Iterable, Optional


MAX_STEPS = 8
TIMESTAMP_PATTERN = re.compile(r"^\d{8}_\d{6}$")


@dataclass(frozen=True)
class SummaryRow:
    """Normalized row from one benchmark summary."""

    model_name: str
    resolution: str
    aggregate_rollout_mad: float
    rollout_sec_per_frame: float
    max_vram_gb: float
    step_mads: tuple[float, ...]


def _as_float(value: Any) -> Optional[float]:
    """Convert numeric-like CSV values to float."""
    if value in (None, ""):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(parsed) or math.isinf(parsed):
        return None
    return parsed


def _parse_literal(value: Any) -> Any:
    """Safely parse Python-literal style list/dict fields from older summaries."""
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        return ast.literal_eval(value)
    except (SyntaxError, ValueError):
        return None


def _model_name(row: dict[str, Any]) -> str:
    """Derive a compact, paper-friendly model name."""
    model = str(row.get("model") or "")
    model_run_key = str(row.get("model_run_key") or "")
    run_dir = str(row.get("run_dir") or "")
    source = model or model_run_key
    stem = Path(source).stem if source else model_run_key.split("_")[0]
    if not stem and run_dir:
        stem = Path(run_dir).parent.name.split("_")[0]

    if stem in {"ltx-2b", "ltxv-2b-0.9.8-distilled"}:
        return "LTX 2B"
    if stem in {"ltx-2b-fp8", "ltxv-2b-0.9.8-distilled-fp8"}:
        return "LTX 2B FP8"
    if stem in {"ltx-13b", "ltxv-13b-0.9.8-distilled"}:
        return "LTX 13B"
    if stem in {"ltx-13b-fp8", "ltxv-13b-0.9.8-distilled-fp8"}:
        return "LTX 13B FP8"
    if stem == "svd-1.1":
        return "SVD 1.1"
    if stem in {"wan-vace-1.3b", "wan2.1-vace-1.3b"}:
        return "Wan VACE 1.3B"
    if stem == "wan-i2v":
        return "Wan I2V 1.3B"
    return stem.replace("-", " ").title() if stem else "Unknown"


def _resolution(row: dict[str, Any]) -> str:
    """Extract resolution as width x height."""
    explicit = str(row.get("clip_resolution") or "").strip()
    if explicit:
        return explicit

    resolution = _parse_literal(row.get("resolution"))
    if isinstance(resolution, (list, tuple)) and len(resolution) == 2:
        height, width = int(resolution[0]), int(resolution[1])
        return f"{width}x{height}"

    search_text = " ".join(
        str(row.get(key) or "") for key in ("model_run_key", "run_dir", "result_json", "output_video")
    )
    match = re.search(r"_(\d+)x(\d+)_\d+f_seed", search_text)
    if match:
        height, width = match.groups()
        return f"{width}x{height}"
    return "unknown"


def discover_summary_csvs(results_root: str | Path = "results") -> list[Path]:
    """Find or create summaries for timestamp result folders."""
    root = Path(results_root).expanduser()
    if not root.exists():
        raise FileNotFoundError(f"Results root not found: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Results root is not a directory: {root}")

    try:
        from summarize_results import summarize_results
    except ImportError as exc:
        raise ImportError("Auto-discovery requires scripts/summarize_results.py to be importable.") from exc

    summary_paths: list[Path] = []
    for timestamp_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        if not TIMESTAMP_PATTERN.match(timestamp_dir.name):
            continue
        result_count = sum(1 for path in timestamp_dir.rglob("result.json") if path.is_file())
        if result_count == 0:
            continue
        summary_csv = timestamp_dir / "summary.csv"
        if not summary_csv.exists():
            summarize_results(timestamp_dir, max_steps=MAX_STEPS)
        if summary_csv.exists():
            summary_paths.append(summary_csv)
    return summary_paths


def _step_mads(row: dict[str, Any]) -> Optional[tuple[float, ...]]:
    """Extract per-step MAD values from current or legacy summary formats."""
    values = [_as_float(row.get(f"mad_step_{step}")) for step in range(1, MAX_STEPS + 1)]
    if all(value is not None for value in values):
        return tuple(value for value in values if value is not None)

    by_step = _parse_literal(row.get("mean_absolute_difference_by_step"))
    if isinstance(by_step, list):
        parsed: list[Optional[float]] = [None] * MAX_STEPS
        for item in by_step:
            if not isinstance(item, dict):
                continue
            step = int(item.get("prediction_step", 0))
            if 1 <= step <= MAX_STEPS:
                parsed[step - 1] = _as_float(item.get("mad"))
        if all(value is not None for value in parsed):
            return tuple(value for value in parsed if value is not None)

    per_frame = _parse_literal(row.get("mean_absolute_difference_per_frame"))
    if isinstance(per_frame, list):
        parsed = [_as_float(value) for value in per_frame[:MAX_STEPS]]
        if len(parsed) == MAX_STEPS and all(value is not None for value in parsed):
            return tuple(value for value in parsed if value is not None)

    return None


def _aggregate_mad(row: dict[str, Any], step_mads: tuple[float, ...]) -> float:
    """Use aggregate rollout MAD when present, otherwise average step MADs."""
    value = _as_float(
        row.get("aggregate_rollout_mad")
        or row.get("rollout_mean_absolute_difference")
        or row.get("global_mean_absolute_difference")
    )
    return value if value is not None else mean(step_mads)


def _load_result_payload(row: dict[str, Any]) -> dict[str, Any]:
    """Load referenced result.json for legacy summaries with missing columns."""
    result_path = str(row.get("result_json") or "").strip()
    if not result_path:
        return {}
    path = Path(result_path).expanduser()
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _sec_per_rollout_frame(row: dict[str, Any], result_payload: dict[str, Any]) -> Optional[float]:
    """Extract rollout sec/frame, falling back for older result schemas."""
    value = _as_float(row.get("rollout_sec_per_frame") or result_payload.get("rollout_sec_per_frame"))
    if value is not None:
        return value

    time_per_frame_ms = _as_float(row.get("time_per_frame_ms") or result_payload.get("time_per_frame_ms"))
    if time_per_frame_ms is not None:
        return time_per_frame_ms / 1000.0

    total_time_sec = _as_float(row.get("total_time_sec") or result_payload.get("total_time_sec"))
    prediction_horizon = int(result_payload.get("prediction_horizon") or MAX_STEPS)
    if total_time_sec is not None and prediction_horizon > 0:
        return total_time_sec / prediction_horizon
    return None


def load_summary_rows(summary_paths: Iterable[str | Path]) -> list[SummaryRow]:
    """Load and normalize successful benchmark rows from one or more summary CSVs."""
    rows: list[SummaryRow] = []
    for summary_path in summary_paths:
        path = Path(summary_path).expanduser()
        with path.open("r", newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for raw in reader:
                if raw.get("status") and raw.get("status") != "success":
                    continue
                result_payload = _load_result_payload(raw)
                step_mads = _step_mads(raw)
                if step_mads is None and result_payload:
                    step_mads = _step_mads(result_payload)
                sec_per_frame = _sec_per_rollout_frame(raw, result_payload)
                vram = _as_float(raw.get("max_vram_gb") or result_payload.get("max_vram_gb"))
                if step_mads is None or sec_per_frame is None or vram is None:
                    continue
                metadata_row = {**result_payload, **raw}
                rows.append(
                    SummaryRow(
                        model_name=_model_name(metadata_row),
                        resolution=_resolution(metadata_row),
                        aggregate_rollout_mad=_aggregate_mad(metadata_row, step_mads),
                        rollout_sec_per_frame=sec_per_frame,
                        max_vram_gb=vram,
                        step_mads=step_mads,
                    )
                )
    return rows


def _group_rows(rows: Iterable[SummaryRow]) -> dict[tuple[str, str], list[SummaryRow]]:
    """Group rows by model and resolution."""
    grouped: dict[tuple[str, str], list[SummaryRow]] = defaultdict(list)
    for row in rows:
        grouped[(row.model_name, row.resolution)].append(row)
    return dict(grouped)


def _mean_std(values: list[float]) -> tuple[float, float]:
    """Return mean and sample std, using zero std for singletons."""
    return mean(values), stdev(values) if len(values) > 1 else 0.0


def aggregate_rows(rows: list[SummaryRow]) -> list[dict[str, Any]]:
    """Aggregate clip-level rows into model/resolution summaries."""
    aggregate: list[dict[str, Any]] = []
    for (model_name, resolution), group in sorted(_group_rows(rows).items()):
        mad_mean, mad_std = _mean_std([row.aggregate_rollout_mad for row in group])
        sec_mean, sec_std = _mean_std([row.rollout_sec_per_frame for row in group])
        vram_mean, vram_std = _mean_std([row.max_vram_gb for row in group])
        step_means = [mean(row.step_mads[index] for row in group) for index in range(MAX_STEPS)]
        aggregate.append(
            {
                "model": model_name,
                "resolution": resolution,
                "n": len(group),
                "mad_mean": mad_mean,
                "mad_std": mad_std,
                "sec_per_frame_mean": sec_mean,
                "sec_per_frame_std": sec_std,
                "vram_mean": vram_mean,
                "vram_std": vram_std,
                "step_mads": step_means,
            }
        )
    return aggregate


def write_aggregate_csv(path: Path, aggregate: list[dict[str, Any]]) -> None:
    """Write aggregate model/resolution statistics."""
    fieldnames = [
        "model",
        "resolution",
        "n",
        "mad_mean",
        "mad_std",
        "sec_per_frame_mean",
        "sec_per_frame_std",
        "vram_mean",
        "vram_std",
        *[f"mad_step_{step}" for step in range(1, MAX_STEPS + 1)],
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for item in aggregate:
            writer.writerow(
                {
                    "model": item["model"],
                    "resolution": item["resolution"],
                    "n": item["n"],
                    "mad_mean": item["mad_mean"],
                    "mad_std": item["mad_std"],
                    "sec_per_frame_mean": item["sec_per_frame_mean"],
                    "sec_per_frame_std": item["sec_per_frame_std"],
                    "vram_mean": item["vram_mean"],
                    "vram_std": item["vram_std"],
                    **{
                        f"mad_step_{step}": item["step_mads"][step - 1]
                        for step in range(1, MAX_STEPS + 1)
                    },
                }
            )


def write_latex_table(path: Path, aggregate: list[dict[str, Any]]) -> str:
    """Write a LaTeX tabular with mean +/- std metrics."""
    lines = [
        r"\begin{tabular}{llrrr}",
        r"\toprule",
        r"Model & Resolution & MAD & Sec/Frame & VRAM (GB) \\",
        r"\midrule",
    ]
    for item in aggregate:
        lines.append(
            f"{item['model']} & {item['resolution']} & "
            f"{item['mad_mean']:.2f} $\\pm$ {item['mad_std']:.2f} & "
            f"{item['sec_per_frame_mean']:.2f} $\\pm$ {item['sec_per_frame_std']:.2f} & "
            f"{item['vram_mean']:.2f} $\\pm$ {item['vram_std']:.2f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    table = "\n".join(lines)
    path.write_text(table, encoding="utf-8")
    return table


def load_extended_aggregate(path: Path) -> list[dict[str, Any]]:
    """Load optional extended MAD/SSIM aggregate rows."""
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_extended_quality_table(path: Path, rows: list[dict[str, Any]]) -> str:
    """Write a compact optional quality table with MAD and SSIM."""
    if not rows:
        return ""
    lines = [
        r"\begin{tabular}{lllrr}",
        r"\toprule",
        r"Method & Type & Resolution & MAD & SSIM \\",
        r"\midrule",
    ]
    for row in rows:
        lines.append(
            f"{row['method']} & {row['method_type']} & {row['resolution']} & "
            f"{float(row['mad_mean']):.2f} $\\pm$ {float(row['mad_std']):.2f} & "
            f"{float(row['ssim_mean']):.3f} $\\pm$ {float(row['ssim_std']):.3f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    table = "\n".join(lines)
    path.write_text(table, encoding="utf-8")
    return table


def _short_label(item: dict[str, Any]) -> str:
    """Return a compact label suitable for one-column figures."""
    model = str(item["model"])
    resolution = str(item["resolution"])
    width = resolution.split("x", maxsplit=1)[0]
    model_labels = {
        "LTX 2B": "LTX-2B",
        "LTX 2B FP8": "LTX-2B-FP8",
        "LTX 13B": "LTX-13B",
        "LTX 13B FP8": "LTX-13B-FP8",
        "SVD 1.1": "SVD",
        "Wan I2V 1.3B": "Wan-I2V",
        "Wan VACE 1.3B": "Wan-VACE",
    }
    return f"{model_labels.get(model, model)} {width}"


def _style_for_index(index: int) -> dict[str, Any]:
    """Cycle grayscale-friendly line and marker styles."""
    markers = ["o", "s", "^", "D", "v", "P", "X", "*", "<", ">"]
    linestyles = ["-", "--", "-.", ":"]
    return {
        "marker": markers[index % len(markers)],
        "linestyle": linestyles[(index // len(markers)) % len(linestyles)],
    }


def _legend_columns(count: int) -> int:
    """Pick a compact legend column count for single-column figures."""
    if count <= 4:
        return 2
    if count <= 9:
        return 3
    return 4


def make_plots(figures_dir: Path, aggregate: list[dict[str, Any]]) -> None:
    """Create temporal-error and performance-tradeoff plots."""
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError("Plot generation requires matplotlib. Install with: pip install matplotlib") from exc

    figures_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 6.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    plt.figure(figsize=(8, 5))
    for item in aggregate:
        label = f"{item['model']} ({item['resolution']})"
        plt.plot(range(1, MAX_STEPS + 1), item["step_mads"], marker="o", linewidth=2, label=label)
    plt.xlabel("Prediction step")
    plt.ylabel("MAD")
    plt.title("Temporal rollout error")
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(figures_dir / "temporal_error.png", dpi=300)
    plt.savefig(figures_dir / "temporal_error.pdf")
    plt.close()

    plt.figure(figsize=(7, 5))
    for item in aggregate:
        x = item["sec_per_frame_mean"]
        y = item["mad_mean"]
        label = f"{item['model']} {item['resolution']}"
        plt.scatter([x], [y], s=55)
        plt.annotate(label, (x, y), textcoords="offset points", xytext=(6, 5), fontsize=8)
    plt.xlabel("Rollout sec/frame")
    plt.ylabel("Aggregate rollout MAD")
    plt.title("Quality / speed tradeoff")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(figures_dir / "performance_tradeoff.png", dpi=300)
    plt.savefig(figures_dir / "performance_tradeoff.pdf")
    plt.close()

    fig, ax = plt.subplots(figsize=(3.45, 2.35), constrained_layout=False)
    steps = list(range(1, MAX_STEPS + 1))
    for index, item in enumerate(aggregate):
        style = _style_for_index(index)
        ax.plot(
            steps,
            item["step_mads"],
            color=f"C{index % 10}",
            linewidth=1.35,
            markersize=3.2,
            markeredgewidth=0.7,
            label=_short_label(item),
            **style,
        )
    ax.set_xlabel("Prediction step")
    ax.set_ylabel("MAD")
    ax.set_xticks(steps)
    ax.grid(True, linewidth=0.45, alpha=0.35)
    ax.tick_params(axis="both", pad=1.5)
    legend = ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.30),
        ncol=_legend_columns(len(aggregate)),
        frameon=False,
        columnspacing=0.9,
        handlelength=1.7,
        handletextpad=0.35,
        borderaxespad=0.0,
    )
    fig.subplots_adjust(left=0.15, right=0.99, top=0.98, bottom=0.38)
    fig.savefig(figures_dir / "temporal_error_singlecol.png", dpi=450, bbox_inches="tight", bbox_extra_artists=(legend,))
    fig.savefig(figures_dir / "temporal_error_singlecol.pdf", bbox_inches="tight", bbox_extra_artists=(legend,))
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.45, 2.45), constrained_layout=False)
    legend_handles = []
    legend_labels = []
    for index, item in enumerate(aggregate, start=1):
        style = _style_for_index(index - 1)
        x = item["sec_per_frame_mean"]
        y = item["mad_mean"]
        scatter = ax.scatter(
            [x],
            [y],
            s=30,
            color=f"C{(index - 1) % 10}",
            marker=style["marker"],
            linewidths=0.65,
            edgecolors="black",
            label=f"{index}: {_short_label(item)}",
            zorder=3,
        )
        ax.annotate(
            str(index),
            (x, y),
            textcoords="offset points",
            xytext=(4, 4),
            fontsize=6.5,
            weight="bold",
        )
        legend_handles.append(scatter)
        legend_labels.append(f"{index}: {_short_label(item)}")
    ax.set_xlabel("Rollout sec/frame")
    ax.set_ylabel("Aggregate MAD")
    ax.grid(True, linewidth=0.45, alpha=0.35)
    ax.tick_params(axis="both", pad=1.5)
    legend = ax.legend(
        legend_handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.32),
        ncol=2,
        frameon=False,
        columnspacing=0.75,
        handletextpad=0.25,
        borderaxespad=0.0,
    )
    fig.subplots_adjust(left=0.18, right=0.99, top=0.98, bottom=0.42)
    fig.savefig(
        figures_dir / "performance_tradeoff_singlecol.png",
        dpi=450,
        bbox_inches="tight",
        bbox_extra_artists=(legend,),
    )
    fig.savefig(
        figures_dir / "performance_tradeoff_singlecol.pdf",
        bbox_inches="tight",
        bbox_extra_artists=(legend,),
    )
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    """Build CLI parser."""
    parser = argparse.ArgumentParser(description="Create paper figures and LaTeX tables from summary CSV files.")
    parser.add_argument(
        "summary_csv",
        nargs="*",
        help="Optional summary.csv files. If omitted, scan timestamp folders under --results-root.",
    )
    parser.add_argument("--results-root", default="results", help="Results root to scan when no summary CSVs are given.")
    parser.add_argument("--figures-dir", default="outputs/figures", help="Directory for PNG/PDF figures.")
    parser.add_argument("--tables-dir", default="outputs/tables", help="Directory for LaTeX tables and aggregate CSV.")
    return parser


def main() -> None:
    """CLI entry point."""
    args = build_parser().parse_args()
    summary_paths = [Path(path) for path in args.summary_csv] if args.summary_csv else discover_summary_csvs(args.results_root)
    if not summary_paths:
        raise SystemExit(f"No summary.csv files found under {args.results_root}.")
    rows = load_summary_rows(summary_paths)
    if not rows:
        raise SystemExit("No successful rows with complete MAD/runtime/VRAM data were found.")

    figures_dir = Path(args.figures_dir)
    tables_dir = Path(args.tables_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    aggregate = aggregate_rows(rows)
    aggregate_csv = tables_dir / "main_results_aggregate.csv"
    table_path = tables_dir / "main_results_table.tex"
    write_aggregate_csv(aggregate_csv, aggregate)
    table = write_latex_table(table_path, aggregate)
    make_plots(figures_dir, aggregate)

    extended_path = tables_dir / "extended_metrics_aggregate.csv"
    extended_rows = load_extended_aggregate(extended_path)
    extended_table_path = tables_dir / "extended_quality_table.tex"
    extended_table = write_extended_quality_table(extended_table_path, extended_rows)

    print(f"Loaded summaries: {len(summary_paths)}")
    print(f"Loaded clip-level rows: {len(rows)}")
    print(f"Aggregated model/resolution rows: {len(aggregate)}")
    print(f"Wrote: {figures_dir / 'temporal_error.png'}")
    print(f"Wrote: {figures_dir / 'temporal_error.pdf'}")
    print(f"Wrote: {figures_dir / 'performance_tradeoff.png'}")
    print(f"Wrote: {figures_dir / 'performance_tradeoff.pdf'}")
    print(f"Wrote: {aggregate_csv}")
    print(f"Wrote: {table_path}")
    if extended_table:
        print(f"Wrote: {extended_table_path}")
    print("\nLaTeX table preview:\n")
    print(table)
    if extended_table:
        print("\nExtended quality table preview:\n")
        print(extended_table)


if __name__ == "__main__":
    main()
