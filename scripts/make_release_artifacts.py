#!/usr/bin/env python3
"""Regenerate small release artifacts from frozen CSVs only."""

from __future__ import annotations

import argparse
import csv
import os
from collections import defaultdict
from pathlib import Path


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def make_n30_quality_table(rows: list[dict[str, str]], out_path: Path) -> None:
    methods = [
        ("Persistence", "Persistence"),
        ("History Farneback (9-frame transported median)", "History Farneback (9-frame)"),
        ("LTX 2B", "LTX-2B"),
    ]
    by_method = {row["method"]: row for row in rows}
    lines = [
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"Method & $N$ & MAD $\downarrow$ & SSIM $\uparrow$ \\",
        r"\midrule",
    ]
    for key, label in methods:
        row = by_method[key]
        lines.append(
            f"{label} & {row['n']} & "
            f"{float(row['mad_mean']):.2f} $\\pm$ {float(row['mad_std']):.2f} & "
            f"{float(row['ssim_mean']):.3f} $\\pm$ {float(row['ssim_std']):.3f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    _write_text(out_path, "\n".join(lines))


def make_n30_paired_table(rows: list[dict[str, str]], out_path: Path) -> None:
    labels = {
        "Persistence": "Persistence",
        "History Farneback (9-frame transported median)": "History Farneback (9-frame)",
    }
    by_key = {(row["baseline"], row["metric"]): row for row in rows if row["model"] == "LTX 2B"}
    lines = [
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Baseline & $\Delta$MAD (95\% CI) & MAD wins & $\Delta$SSIM (95\% CI) & SSIM wins \\",
        r"\midrule",
    ]
    for baseline, label in labels.items():
        mad = by_key[(baseline, "MAD")]
        ssim = by_key[(baseline, "SSIM")]
        lines.append(
            f"{label} & "
            f"{float(mad['mean_difference']):+.2f} [{float(mad['ci95_low']):+.2f}, {float(mad['ci95_high']):+.2f}] & "
            f"{mad['model_wins']}/{mad['n']} & "
            f"{float(ssim['mean_difference']):+.3f} [{float(ssim['ci95_low']):+.3f}, {float(ssim['ci95_high']):+.3f}] & "
            f"{ssim['model_wins']}/{ssim['n']} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    _write_text(out_path, "\n".join(lines))


def make_temporal_mad_plot(rows: list[dict[str, str]], out_path: Path) -> None:
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
    import matplotlib.pyplot as plt
    import numpy as np

    labels = {
        "Persistence": "Persistence",
        "History Farneback (9-frame transported median)": "History Farneback (9-frame)",
        "LTX 2B": "LTX-2B",
    }
    colors = {
        "Persistence": "#4c78a8",
        "History Farneback (9-frame transported median)": "#54a24b",
        "LTX 2B": "#e45756",
    }
    grouped: dict[tuple[str, int], list[float]] = defaultdict(list)
    for row in rows:
        if row["method"] in labels:
            grouped[(row["method"], int(row["prediction_step"]))].append(float(row["mad"]))

    fig, ax = plt.subplots(figsize=(3.35, 2.15))
    for method, label in labels.items():
        steps = np.arange(1, 9)
        means = np.array([np.mean(grouped[(method, int(step))]) for step in steps])
        stds = np.array([np.std(grouped[(method, int(step))], ddof=1) for step in steps])
        cis = 2.045 * stds / np.sqrt(30)
        ax.plot(steps, means, marker="o", linewidth=1.5, markersize=3, label=label, color=colors[method])
        ax.fill_between(steps, means - cis, means + cis, color=colors[method], alpha=0.14, linewidth=0)
    ax.set_xlabel("Prediction step")
    ax.set_ylabel("MAD")
    ax.set_xticks(range(1, 9))
    ax.set_xticklabels([f"t+{step}" for step in range(1, 9)])
    ax.grid(True, axis="y", linewidth=0.4, alpha=0.35)
    ax.legend(frameon=False, loc="best")
    fig.tight_layout(pad=0.5)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_original_tradeoff(rows: list[dict[str, str]], out_path: Path) -> None:
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(3.45, 2.45))
    for index, row in enumerate(rows, start=1):
        x = float(row["sec_per_frame_mean"])
        y = float(row["mad_mean"])
        ax.scatter([x], [y], s=30, label=f"{index}: {row['model']} {row['resolution']}")
        ax.annotate(str(index), (x, y), textcoords="offset points", xytext=(4, 4), fontsize=6.5, weight="bold")
    ax.set_xlabel("Rollout sec/frame")
    ax.set_ylabel("Aggregate MAD")
    ax.grid(True, linewidth=0.45, alpha=0.35)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=2, frameon=False, fontsize=6.5)
    fig.subplots_adjust(left=0.18, right=0.99, top=0.98, bottom=0.42)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts-dir", default="artifacts")
    parser.add_argument("--out-dir", default="outputs/release_level1")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    artifacts_dir = Path(args.artifacts_dir)
    out_dir = Path(args.out_dir)
    original = _read_csv(artifacts_dir / "original_n5/main_results_aggregate.csv")
    n30_aggregate = _read_csv(artifacts_dir / "expanded_n30/extended_metrics_aggregate.csv")
    n30_paired = _read_csv(artifacts_dir / "expanded_n30/paired_baseline_comparisons.csv")
    n30_steps = _read_csv(artifacts_dir / "expanded_n30/extended_metrics_per_step.csv")

    make_original_tradeoff(original, out_dir / "performance_tradeoff.png")
    make_n30_quality_table(n30_aggregate, out_dir / "expanded_quality_table.tex")
    make_n30_paired_table(n30_paired, out_dir / "paired_comparison_table.tex")
    make_temporal_mad_plot(n30_steps, out_dir / "temporal_mad_n30.png")

    print(f"Wrote {out_dir / 'performance_tradeoff.png'}")
    print(f"Wrote {out_dir / 'expanded_quality_table.tex'}")
    print(f"Wrote {out_dir / 'paired_comparison_table.tex'}")
    print(f"Wrote {out_dir / 'temporal_mad_n30.png'}")


if __name__ == "__main__":
    main()
