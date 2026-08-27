#!/usr/bin/env python3
"""Create compact paper artifacts for the VTC N=30 LTX-2B follow-up."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from typing import Any

import cv2

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from compute_extended_metrics import (  # noqa: E402
    CONDITIONING_LENGTH,
    PREDICTION_HORIZON,
    farneback_history_baseline,
    persistence_baseline,
)
from make_qualitative_figures import (  # noqa: E402
    _compose_grid as _compose_original_qualitative_grid,
    _font as _original_qualitative_font,
    _ground_truth_frames as _original_ground_truth_frames,
    _resize_frame as _original_resize_frame,
)
from src.benchmark.metrics import align_rollout_frames, read_video_frames_rgb  # noqa: E402


METHOD_LABELS = {
    "Persistence": "Persistence",
    "History Farneback (9-frame transported median)": "History Farneback (9-frame)",
    "LTX 2B": "LTX-2B",
}
PAPER_METHODS = [
    "Persistence",
    "History Farneback (9-frame transported median)",
    "LTX 2B",
]
PAIR_BASELINES = [
    "Persistence",
    "History Farneback (9-frame transported median)",
]
COLORS = {
    "Persistence": "#4c78a8",
    "History Farneback (9-frame transported median)": "#54a24b",
    "LTX 2B": "#e45756",
}
HORIZONS = [1, 4, 8]
FULL_ROLLOUT_CELL_WIDTH = 220
FULL_ROLLOUT_ROW_LABEL_WIDTH = 190
FULL_ROLLOUT_HEADER_HEIGHT = 58
FULL_ROLLOUT_ROW_GAP = 4
FULL_ROLLOUT_COL_GAP = 3


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _float(row: dict[str, Any], key: str) -> float:
    value = float(row[key])
    if not math.isfinite(value):
        raise ValueError(f"Non-finite {key}: {row}")
    return value


def _fmt_mean_std(mean_value: float, std_value: float, digits: int = 2) -> str:
    return f"{mean_value:.{digits}f} $\\pm$ {std_value:.{digits}f}"


def _fmt_ssim(mean_value: float, std_value: float) -> str:
    return f"{mean_value:.3f} $\\pm$ {std_value:.3f}"


def _fmt_ci(row: dict[str, str], digits: int) -> str:
    mean_value = float(row["mean_difference"])
    low = float(row["ci95_low"])
    high = float(row["ci95_high"])
    return f"{mean_value:+.{digits}f} [{low:+.{digits}f}, {high:+.{digits}f}]"


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def validate_sources(
    *,
    tables_dir: Path,
    results_root: Path,
    manifest_path: Path,
) -> dict[str, Any]:
    """Validate that the source CSVs contain exactly the intended N=30 evaluation."""
    manifest_rows = _read_csv(manifest_path)
    manifest_ids = {row["clip_id"] for row in manifest_rows}
    if len(manifest_rows) != 30 or len(manifest_ids) != 30:
        raise ValueError(f"Expected 30 unique manifest clips, found rows={len(manifest_rows)}, unique={len(manifest_ids)}")

    aggregate_rows = _read_csv(tables_dir / "extended_metrics_aggregate.csv")
    clip_rows = _read_csv(tables_dir / "extended_metrics_per_clip.csv")
    step_rows = _read_csv(tables_dir / "extended_metrics_per_step.csv")
    paired_rows = _read_csv(tables_dir / "paired_baseline_comparisons.csv")

    paper_clip_rows = [row for row in clip_rows if row["method"] in PAPER_METHODS]
    counts = Counter((row["method_type"], row["method"], row["resolution"]) for row in paper_clip_rows)
    expected_counts = {
        ("baseline", "Persistence", "512x320"): 30,
        ("baseline", "History Farneback (9-frame transported median)", "512x320"): 30,
        ("model", "LTX 2B", "512x320"): 30,
    }
    if counts != expected_counts:
        raise ValueError(f"Unexpected paper method counts: {counts}")

    ltx_ids = {row["clip_id"] for row in clip_rows if row["method_type"] == "model" and row["method"] == "LTX 2B"}
    if ltx_ids != manifest_ids:
        raise ValueError("LTX-2B clip IDs do not exactly match the N=30 manifest.")

    model_results = []
    for path in sorted(results_root.glob("20*/**/result.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        model_results.append((path, payload))
    success = [(path, payload) for path, payload in model_results if payload.get("status") == "success"]
    if len(success) != 30:
        raise ValueError(f"Expected 30 successful LTX result JSONs, found {len(success)}")
    if {payload.get("clip_id") for _, payload in success} != manifest_ids:
        raise ValueError("Successful LTX result JSON clip IDs do not match the manifest.")
    if any(payload.get("clip_resolution") != "512x320" for _, payload in success):
        raise ValueError("At least one successful LTX result is not 512x320.")
    if any("ltx-2b" not in str(payload.get("model", "")).lower() for _, payload in success):
        raise ValueError("At least one successful model result is not LTX-2B.")

    for baseline in PAIR_BASELINES:
        for metric in ("MAD", "SSIM"):
            rows = [
                row for row in paired_rows
                if row["model"] == "LTX 2B" and row["baseline"] == baseline and row["metric"] == metric
            ]
            if len(rows) != 1:
                raise ValueError(f"Expected one paired row for {baseline} {metric}, found {len(rows)}")
            clip_ids = set(rows[0]["clip_ids"].split(";"))
            if clip_ids != manifest_ids:
                raise ValueError(f"Paired row {baseline} {metric} does not contain exact manifest clip IDs.")

    consistency_path = tables_dir / "historical_mad_consistency.csv"
    if consistency_path.exists():
        deltas = [abs(float(row["abs_mad_delta"])) for row in _read_csv(consistency_path)]
        if len(deltas) != 30 or max(deltas) > 1e-5:
            raise ValueError(f"Historical MAD consistency failed: n={len(deltas)}, max={max(deltas) if deltas else None}")

    return {
        "aggregate_rows": aggregate_rows,
        "clip_rows": clip_rows,
        "step_rows": step_rows,
        "paired_rows": paired_rows,
        "manifest_rows": manifest_rows,
        "success_results": success,
    }


def make_quality_table(aggregate_rows: list[dict[str, str]], output_path: Path) -> None:
    rows = {row["method"]: row for row in aggregate_rows if row["method"] in PAPER_METHODS}
    best_mad = min(float(rows[method]["mad_mean"]) for method in PAPER_METHODS)
    best_ssim = max(float(rows[method]["ssim_mean"]) for method in PAPER_METHODS)
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Expanded N=30 validation at 512$\times$320 on three deterministic Town01 source sequences. Values are mean $\pm$ sample standard deviation over clips.}",
        r"\label{tab:vtc-n30-quality}",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"Method & $N$ & MAD $\downarrow$ & SSIM $\uparrow$ \\",
        r"\midrule",
    ]
    for method in PAPER_METHODS:
        row = rows[method]
        mad = _fmt_mean_std(float(row["mad_mean"]), float(row["mad_std"]), digits=2)
        ssim = _fmt_ssim(float(row["ssim_mean"]), float(row["ssim_std"]))
        if float(row["mad_mean"]) == best_mad:
            mad = rf"\textbf{{{mad}}}"
        if float(row["ssim_mean"]) == best_ssim:
            ssim = rf"\textbf{{{ssim}}}"
        lines.append(f"{METHOD_LABELS[method]} & {row['n']} & {mad} & {ssim} \\\\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    _write_text(output_path, "\n".join(lines))


def make_paired_table(paired_rows: list[dict[str, str]], output_path: Path) -> None:
    by_key = {(row["baseline"], row["metric"]): row for row in paired_rows}
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Paired clip-level differences for LTX-2B relative to the N=30 baselines. $\Delta$ is LTX-2B minus baseline; negative $\Delta$MAD and positive $\Delta$SSIM favor LTX-2B.}",
        r"\label{tab:vtc-n30-paired}",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Baseline & $\Delta$MAD (95\% CI) & MAD wins & $\Delta$SSIM (95\% CI) & SSIM wins \\",
        r"\midrule",
    ]
    for baseline in PAIR_BASELINES:
        mad_row = by_key[(baseline, "MAD")]
        ssim_row = by_key[(baseline, "SSIM")]
        lines.append(
            f"{METHOD_LABELS[baseline]} & "
            f"{_fmt_ci(mad_row, 2)} & "
            f"{mad_row['model_wins']}/{mad_row['n']} & "
            f"{_fmt_ci(ssim_row, 3)} & "
            f"{ssim_row['model_wins']}/{ssim_row['n']} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    _write_text(output_path, "\n".join(lines))


def make_runtime_table(
    *,
    aggregate_rows: list[dict[str, str]],
    runtime_rows: list[dict[str, str]],
    success_results: list[tuple[Path, dict[str, Any]]],
    output_path: Path,
) -> None:
    ltx_times = [float(payload["total_time_sec"]) for _, payload in success_results if payload.get("total_time_sec") is not None]
    ltx_spf = [float(payload["rollout_sec_per_frame"]) for _, payload in success_results if payload.get("rollout_sec_per_frame") is not None]
    ltx_vram = [float(payload["max_vram_gb"]) for _, payload in success_results if payload.get("max_vram_gb") is not None]
    runtime_by_method = {row["method"]: row for row in runtime_rows}
    rows = [
        (
            "Persistence",
            "CPU",
            float(runtime_by_method["Persistence"]["total_algorithm_sec_mean"]),
            float(runtime_by_method["Persistence"]["decode_sec_mean"]),
            "",
            "",
        ),
        (
            "History Farneback (9-frame)",
            "CPU",
            float(runtime_by_method["History Farneback (9-frame transported median)"]["total_algorithm_sec_mean"]),
            float(runtime_by_method["History Farneback (9-frame transported median)"]["decode_sec_mean"]),
            "",
            "",
        ),
        (
            "LTX-2B",
            "RTX 6000 Ada",
            sum(ltx_times) / len(ltx_times),
            None,
            sum(ltx_spf) / len(ltx_spf),
            max(ltx_vram) if ltx_vram else "",
        ),
    ]
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Runtime summary for the N=30 validation. Classical methods ran on CPU; LTX-2B ran on RTX 6000 Ada. Decode is excluded from classical algorithm latency. The 8-frame source horizon at 15 FPS is approximately 0.533 s.}",
        r"\label{tab:vtc-n30-runtime}",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Method & Hardware & Rollout latency (s) & Sec/frame & Peak VRAM (GB) \\",
        r"\midrule",
    ]
    for method, hardware, rollout, decode, sec_per_frame, vram in rows:
        sec_text = "--" if sec_per_frame in (None, "") else f"{float(sec_per_frame):.2f}"
        vram_text = "--" if vram in (None, "") else f"{float(vram):.1f}"
        lines.append(f"{method} & {hardware} & {rollout:.3f} & {sec_text} & {vram_text} \\\\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    _write_text(output_path, "\n".join(lines))


def _step_stats(step_rows: list[dict[str, str]], metric: str) -> dict[str, list[tuple[int, float, float]]]:
    grouped: dict[tuple[str, int], list[float]] = defaultdict(list)
    for row in step_rows:
        if row["method"] not in PAPER_METHODS:
            continue
        grouped[(row["method"], int(row["prediction_step"]))].append(float(row[metric]))
    output: dict[str, list[tuple[int, float, float]]] = {}
    for method in PAPER_METHODS:
        values = []
        for step in range(1, PREDICTION_HORIZON + 1):
            items = grouped[(method, step)]
            if len(items) != 30:
                raise ValueError(f"Expected 30 step values for {method} step {step}, found {len(items)}")
            mean_value = sum(items) / len(items)
            std = float(np.std(items, ddof=1))
            ci = 2.045 * std / math.sqrt(len(items))
            values.append((step, mean_value, ci))
        output[method] = values
    return output


def make_temporal_plot(step_rows: list[dict[str, str]], *, metric: str, output_prefix: Path) -> None:
    stats = _step_stats(step_rows, metric)
    plt.rcParams.update({
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "legend.fontsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    fig, ax = plt.subplots(figsize=(3.35, 2.15))
    for method in PAPER_METHODS:
        points = stats[method]
        steps = np.array([item[0] for item in points])
        means = np.array([item[1] for item in points])
        cis = np.array([item[2] for item in points])
        ax.plot(steps, means, marker="o", linewidth=1.5, markersize=3, label=METHOD_LABELS[method], color=COLORS[method])
        ax.fill_between(steps, means - cis, means + cis, color=COLORS[method], alpha=0.14, linewidth=0)
    ax.set_xlabel("Prediction step")
    ax.set_ylabel("MAD" if metric == "mad" else "SSIM")
    ax.set_xticks(range(1, PREDICTION_HORIZON + 1))
    ax.set_xticklabels([f"t+{step}" for step in range(1, PREDICTION_HORIZON + 1)])
    ax.grid(True, axis="y", linewidth=0.4, alpha=0.35)
    ax.legend(frameon=False, loc="best")
    fig.tight_layout(pad=0.5)
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_prefix.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output_prefix.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def select_qualitative_clips(clip_rows: list[dict[str, str]]) -> tuple[str, str | None, list[dict[str, Any]]]:
    by_clip = defaultdict(dict)
    for row in clip_rows:
        if row["method"] in {"LTX 2B", "History Farneback (9-frame transported median)"}:
            by_clip[row["clip_id"]][row["method"]] = float(row["rollout_mad"])
    diffs = []
    for clip_id, values in by_clip.items():
        if set(values) == {"LTX 2B", "History Farneback (9-frame transported median)"}:
            diffs.append({
                "clip_id": clip_id,
                "diff": values["LTX 2B"] - values["History Farneback (9-frame transported median)"],
            })
    if len(diffs) != 30:
        raise ValueError(f"Expected 30 LTX-history paired differences, found {len(diffs)}")
    median_diff = median(item["diff"] for item in diffs)
    typical = min(diffs, key=lambda item: (abs(item["diff"] - median_diff), item["clip_id"]))
    ltx_wins = [item for item in diffs if item["diff"] < 0]
    ltx_win_clip = None
    if ltx_wins:
        median_win = median(item["diff"] for item in ltx_wins)
        ltx_win_clip = min(ltx_wins, key=lambda item: (abs(item["diff"] - median_win), item["clip_id"]))["clip_id"]
    return typical["clip_id"], ltx_win_clip, diffs


def _percentile(values: list[float], percentile: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), percentile, method="linear"))


def _clip_metrics_by_id(clip_rows: list[dict[str, str]], manifest_rows: list[dict[str, str]]) -> dict[str, dict[str, Any]]:
    source_by_clip = {row["clip_id"]: row["source_image_dir"] for row in manifest_rows}
    metrics: dict[str, dict[str, Any]] = defaultdict(dict)
    for row in clip_rows:
        clip_id = row["clip_id"]
        method = row["method"]
        if method not in PAPER_METHODS:
            continue
        metrics[clip_id][method] = {
            "mad": float(row["rollout_mad"]),
            "ssim": float(row["rollout_ssim"]),
        }
        metrics[clip_id]["source_sequence"] = source_by_clip.get(clip_id, "")
    complete = {}
    for clip_id, values in metrics.items():
        if all(method in values for method in PAPER_METHODS):
            complete[clip_id] = values
    if len(complete) != 30:
        raise ValueError(f"Expected complete metrics for 30 clips, found {len(complete)}")
    return complete


def _nearest_unused(
    candidates: list[tuple[str, float]],
    target: float,
    used: set[str],
) -> tuple[str, float]:
    available = [item for item in candidates if item[0] not in used]
    if not available:
        raise ValueError("No unused candidate clips remain.")
    return min(available, key=lambda item: (abs(item[1] - target), item[0]))


def select_qualitative_candidates(
    clip_rows: list[dict[str, str]],
    manifest_rows: list[dict[str, str]],
) -> list[dict[str, Any]]:
    """Select review candidates from deterministic numerical criteria only."""
    metrics = _clip_metrics_by_id(clip_rows, manifest_rows)
    pairdiffs = [
        (clip_id, values["LTX 2B"]["mad"] - values["History Farneback (9-frame transported median)"]["mad"])
        for clip_id, values in metrics.items()
    ]
    history_mads = [
        (clip_id, values["History Farneback (9-frame transported median)"]["mad"])
        for clip_id, values in metrics.items()
    ]
    ltx_wins = [(clip_id, diff) for clip_id, diff in pairdiffs if diff < 0.0]
    rules = [
        (
            "median_typical",
            pairdiffs,
            _percentile([value for _, value in pairdiffs], 50),
            "closest to median LTX-2B minus History Farneback MAD difference",
        ),
        (
            "q25_pairdiff",
            pairdiffs,
            _percentile([value for _, value in pairdiffs], 25),
            "closest to 25th percentile LTX-2B minus History Farneback MAD difference",
        ),
        (
            "q75_pairdiff",
            pairdiffs,
            _percentile([value for _, value in pairdiffs], 75),
            "closest to 75th percentile LTX-2B minus History Farneback MAD difference",
        ),
        (
            "median_history_mad",
            history_mads,
            _percentile([value for _, value in history_mads], 50),
            "closest to median History Farneback rollout MAD",
        ),
        (
            "q75_history_mad",
            history_mads,
            _percentile([value for _, value in history_mads], 75),
            "closest to 75th percentile History Farneback rollout MAD; not the maximum-error clip",
        ),
    ]
    if ltx_wins:
        rules.append(
            (
                "ltx_win_median",
                ltx_wins,
                _percentile([value for _, value in ltx_wins], 50),
                "among clips where LTX-2B beats History Farneback on MAD, closest to median LTX-win difference",
            )
        )

    used: set[str] = set()
    selected: list[dict[str, Any]] = []
    max_history = max(value for _, value in history_mads)
    for category, candidates, target, reason in rules:
        filtered = candidates
        if category == "q75_history_mad":
            filtered = [(clip_id, value) for clip_id, value in candidates if value < max_history]
        clip_id, criterion_value = _nearest_unused(filtered, target, used)
        used.add(clip_id)
        values = metrics[clip_id]
        ltx_mad = values["LTX 2B"]["mad"]
        persistence_mad = values["Persistence"]["mad"]
        history_mad = values["History Farneback (9-frame transported median)"]["mad"]
        selected.append(
            {
                "selection_category": category,
                "clip_id": clip_id,
                "source_sequence": values["source_sequence"],
                "LTX_MAD": ltx_mad,
                "Persistence_MAD": persistence_mad,
                "History_Farneback_MAD": history_mad,
                "LTX_minus_Persistence_MAD": ltx_mad - persistence_mad,
                "LTX_minus_History_MAD": ltx_mad - history_mad,
                "LTX_SSIM": values["LTX 2B"]["ssim"],
                "Persistence_SSIM": values["Persistence"]["ssim"],
                "History_Farneback_SSIM": values["History Farneback (9-frame transported median)"]["ssim"],
                "reason_selected": f"{reason}; target={target:.6f}; selected_value={criterion_value:.6f}",
            }
        )
    return selected


def make_full_rollout_style_figure(
    *,
    clip_id: str,
    output_prefix: Path,
    manifest_rows: list[dict[str, str]],
    success_results: list[tuple[Path, dict[str, Any]]],
) -> None:
    """Render a 4-row N=30 candidate with the original paper qualitative style."""
    record = _clip_manifest_record(manifest_rows, clip_id)
    conditioning = read_video_frames_rgb(record["conditioning_video"])
    gt_raw = read_video_frames_rgb(record["ground_truth_video"])
    persistence = persistence_baseline(conditioning, PREDICTION_HORIZON).frames
    history = farneback_history_baseline(conditioning, PREDICTION_HORIZON).frames
    generated = read_video_frames_rgb(_find_ltx_video(success_results, clip_id))
    ltx, _ = align_rollout_frames(
        generated,
        gt_raw,
        conditioning_length=CONDITIONING_LENGTH,
        prediction_horizon=PREDICTION_HORIZON,
    )
    rows = [
        ("GT", _original_ground_truth_frames(Path(record["ground_truth_video"]), cell_width=FULL_ROLLOUT_CELL_WIDTH)),
        ("Persistence", [_original_resize_frame(frame, FULL_ROLLOUT_CELL_WIDTH) for frame in persistence]),
        ("Hist. Farneback", [_original_resize_frame(frame, FULL_ROLLOUT_CELL_WIDTH) for frame in history]),
        ("LTX-2B", [_original_resize_frame(frame, FULL_ROLLOUT_CELL_WIDTH) for frame in ltx]),
    ]
    _compose_original_qualitative_grid(
        rows,
        title=clip_id,
        output_prefix=output_prefix,
        row_label_width=FULL_ROLLOUT_ROW_LABEL_WIDTH,
        header_height=FULL_ROLLOUT_HEADER_HEIGHT,
        row_gap=FULL_ROLLOUT_ROW_GAP,
        col_gap=FULL_ROLLOUT_COL_GAP,
    )


def _candidate_filename(category: str, clip_id: str) -> str:
    return f"candidate_{category}__{clip_id}"


def write_candidate_selection(
    candidates: list[dict[str, Any]],
    *,
    csv_path: Path,
    json_path: Path,
) -> None:
    fieldnames = [
        "selection_category",
        "clip_id",
        "source_sequence",
        "LTX_MAD",
        "Persistence_MAD",
        "History_Farneback_MAD",
        "LTX_minus_Persistence_MAD",
        "LTX_minus_History_MAD",
        "LTX_SSIM",
        "Persistence_SSIM",
        "History_Farneback_SSIM",
        "reason_selected",
    ]
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(candidates)
    _write_text(json_path, json.dumps(candidates, indent=2, sort_keys=True))


def make_candidate_contact_sheet(
    candidates: list[dict[str, Any]],
    *,
    candidates_dir: Path,
    output_path: Path,
) -> None:
    thumb_w = 520
    label_h = 92
    pad = 16
    columns = 2
    rows = math.ceil(len(candidates) / columns)
    font_bold = _original_qualitative_font(18, bold=True)
    font = _original_qualitative_font(15, bold=False)

    thumbs: list[tuple[dict[str, Any], Image.Image]] = []
    for candidate in candidates:
        png = candidates_dir / f"{_candidate_filename(candidate['selection_category'], candidate['clip_id'])}.png"
        image = Image.open(png).convert("RGB")
        thumb_h = round(image.height * thumb_w / image.width)
        thumbs.append((candidate, image.resize((thumb_w, thumb_h), Image.Resampling.BICUBIC)))

    thumb_h = max(image.height for _, image in thumbs)
    canvas = Image.new(
        "RGB",
        (
            columns * thumb_w + (columns + 1) * pad,
            rows * (label_h + thumb_h) + (rows + 1) * pad,
        ),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    for index, (candidate, image) in enumerate(thumbs):
        row = index // columns
        col = index % columns
        x = pad + col * (thumb_w + pad)
        y = pad + row * (label_h + thumb_h + pad)
        short_clip = candidate["clip_id"].replace("_fps15_cond9_gt8_res512x320", "")
        draw.text((x, y), candidate["selection_category"], fill=(0, 0, 0), font=font_bold)
        draw.text((x, y + 22), short_clip, fill=(0, 0, 0), font=font)
        draw.text(
            (x, y + 43),
            (
                f"LTX-Hist MAD={candidate['LTX_minus_History_MAD']:.3f}; "
                f"LTX={candidate['LTX_MAD']:.3f}; "
                f"Hist={candidate['History_Farneback_MAD']:.3f}; "
                f"Pers={candidate['Persistence_MAD']:.3f}"
            ),
            fill=(0, 0, 0),
            font=font,
        )
        canvas.paste(image, (x, y + label_h))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)


def make_qualitative_candidate_review(
    *,
    sources: dict[str, Any],
    tables_dir: Path,
    figures_dir: Path,
) -> list[dict[str, Any]]:
    candidates = select_qualitative_candidates(sources["clip_rows"], sources["manifest_rows"])
    manifest_ids = {row["clip_id"] for row in sources["manifest_rows"]}
    if len({candidate["clip_id"] for candidate in candidates}) != len(candidates):
        raise ValueError("Candidate selection produced duplicate clips.")
    if any(candidate["clip_id"] not in manifest_ids for candidate in candidates):
        raise ValueError("Candidate selection produced a clip outside the N=30 manifest.")

    candidates_dir = figures_dir / "qualitative_candidates"
    for candidate in candidates:
        make_full_rollout_style_figure(
            clip_id=candidate["clip_id"],
            output_prefix=candidates_dir / _candidate_filename(candidate["selection_category"], candidate["clip_id"]),
            manifest_rows=sources["manifest_rows"],
            success_results=sources["success_results"],
        )
    write_candidate_selection(
        candidates,
        csv_path=tables_dir / "qualitative_candidate_selection.csv",
        json_path=tables_dir / "qualitative_candidate_selection.json",
    )
    make_candidate_contact_sheet(
        candidates,
        candidates_dir=candidates_dir,
        output_path=candidates_dir / "contact_sheet.png",
    )
    return candidates


def _resize_rgb(frame: np.ndarray, width: int) -> np.ndarray:
    height = round(frame.shape[0] * width / frame.shape[1])
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)


def _draw_label(canvas: np.ndarray, text: str, origin: tuple[int, int], scale: float = 0.42) -> None:
    cv2.putText(canvas, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, (20, 20, 20), 1, cv2.LINE_AA)


def _find_ltx_video(success_results: list[tuple[Path, dict[str, Any]]], clip_id: str) -> Path:
    for _, payload in success_results:
        if payload.get("clip_id") == clip_id:
            path = Path(str(payload["output_video"]))
            if not path.exists():
                raise FileNotFoundError(path)
            return path
    raise FileNotFoundError(f"No LTX video for {clip_id}")


def _clip_manifest_record(manifest_rows: list[dict[str, str]], clip_id: str) -> dict[str, str]:
    for row in manifest_rows:
        if row["clip_id"] == clip_id:
            return row
    raise KeyError(clip_id)


def make_qualitative_figure(
    *,
    clip_id: str,
    output_prefix: Path,
    manifest_rows: list[dict[str, str]],
    success_results: list[tuple[Path, dict[str, Any]]],
    cell_width: int = 170,
    horizons: list[int] | None = None,
    label_w: int = 132,
    header_h: int = 30,
    pad: int = 6,
) -> None:
    horizons = horizons or HORIZONS
    if any(step < 1 or step > PREDICTION_HORIZON for step in horizons):
        raise ValueError(f"Qualitative horizons must be in 1..{PREDICTION_HORIZON}: {horizons}")
    record = _clip_manifest_record(manifest_rows, clip_id)
    conditioning = read_video_frames_rgb(record["conditioning_video"])
    gt = read_video_frames_rgb(record["ground_truth_video"])
    persistence = persistence_baseline(conditioning, PREDICTION_HORIZON).frames
    history = farneback_history_baseline(conditioning, PREDICTION_HORIZON).frames
    generated = read_video_frames_rgb(_find_ltx_video(success_results, clip_id))
    ltx, _ = align_rollout_frames(generated, gt, conditioning_length=CONDITIONING_LENGTH, prediction_horizon=PREDICTION_HORIZON)

    methods = [
        ("GT", gt),
        ("Persistence", persistence),
        ("Hist. Farneback", history),
        ("LTX-2B", ltx),
    ]
    selected_indices = [step - 1 for step in horizons]
    sample = _resize_rgb(gt[0], cell_width)
    cell_h, cell_w = sample.shape[:2]
    width = label_w + len(horizons) * cell_w + (len(horizons) - 1) * pad
    height = header_h + len(methods) * cell_h + (len(methods) - 1) * pad
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)

    for col, step in enumerate(horizons):
        x = label_w + col * (cell_w + pad)
        _draw_label(canvas, f"t+{step}", (x + 4, max(18, header_h - 7)), scale=0.45)
    for row_idx, (label, frames) in enumerate(methods):
        y = header_h + row_idx * (cell_h + pad)
        _draw_label(canvas, label, (6, y + cell_h // 2 + 5), scale=0.38)
        for col, frame_idx in enumerate(selected_indices):
            x = label_w + col * (cell_w + pad)
            resized = _resize_rgb(frames[frame_idx], cell_width)
            canvas[y:y + cell_h, x:x + cell_w] = resized

    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    rgb = cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(output_prefix.with_suffix(".png")), rgb)
    plt.figure(figsize=(width / 180, height / 180))
    plt.imshow(canvas)
    plt.axis("off")
    plt.tight_layout(pad=0)
    plt.savefig(output_prefix.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0)
    plt.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables-dir", default="outputs/tables/vtc_n30_ltx2b")
    parser.add_argument("--figures-dir", default="outputs/figures/vtc_n30_ltx2b")
    parser.add_argument("--results-root", default="results/vtc_n30_ltx2b")
    parser.add_argument("--manifest", default="manifests/clips/vtc_n30/clip_manifest.csv")
    parser.add_argument(
        "--candidate-review-only",
        action="store_true",
        help="Generate only qualitative candidate review figures and selection metadata.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    tables_dir = Path(args.tables_dir)
    figures_dir = Path(args.figures_dir)
    sources = validate_sources(
        tables_dir=tables_dir,
        results_root=Path(args.results_root),
        manifest_path=Path(args.manifest),
    )

    if args.candidate_review_only:
        candidates = make_qualitative_candidate_review(
            sources=sources,
            tables_dir=tables_dir,
            figures_dir=figures_dir,
        )
        print(f"Wrote {tables_dir / 'qualitative_candidate_selection.csv'}")
        print(f"Wrote {tables_dir / 'qualitative_candidate_selection.json'}")
        print(f"Wrote {figures_dir / 'qualitative_candidates' / 'contact_sheet.png'}")
        for candidate in candidates:
            prefix = figures_dir / "qualitative_candidates" / _candidate_filename(
                candidate["selection_category"],
                candidate["clip_id"],
            )
            print(f"Wrote {prefix.with_suffix('.pdf')} ({candidate['clip_id']})")
            print(f"Wrote {prefix.with_suffix('.png')} ({candidate['clip_id']})")
        return

    make_quality_table(sources["aggregate_rows"], tables_dir / "expanded_quality_table.tex")
    make_paired_table(sources["paired_rows"], tables_dir / "paired_comparison_table.tex")
    make_runtime_table(
        aggregate_rows=sources["aggregate_rows"],
        runtime_rows=_read_csv(tables_dir / "cpu_baseline_runtime_aggregate.csv"),
        success_results=sources["success_results"],
        output_path=tables_dir / "runtime_summary.tex",
    )
    make_temporal_plot(sources["step_rows"], metric="mad", output_prefix=figures_dir / "temporal_mad_n30")
    make_temporal_plot(sources["step_rows"], metric="ssim", output_prefix=figures_dir / "temporal_ssim_n30")

    typical_clip, ltx_win_clip, diffs = select_qualitative_clips(sources["clip_rows"])
    make_qualitative_figure(
        clip_id=typical_clip,
        output_prefix=figures_dir / "qualitative_typical",
        manifest_rows=sources["manifest_rows"],
        success_results=sources["success_results"],
    )
    if ltx_win_clip is not None:
        make_qualitative_figure(
            clip_id=ltx_win_clip,
            output_prefix=figures_dir / "qualitative_ltx_win",
            manifest_rows=sources["manifest_rows"],
            success_results=sources["success_results"],
        )

    selection_path = tables_dir / "qualitative_selection.json"
    _write_text(
        selection_path,
        json.dumps(
            {
                "typical_clip": typical_clip,
                "ltx_win_clip": ltx_win_clip,
                "selection_rule": "typical is closest to median LTX-2B minus history-Farneback MAD difference; optional LTX-win clip is closest to median among clips where LTX-2B beats history Farneback on MAD",
                "paired_differences": sorted(diffs, key=lambda item: item["clip_id"]),
            },
            indent=2,
            sort_keys=True,
        ),
    )

    print(f"Wrote {tables_dir / 'expanded_quality_table.tex'}")
    print(f"Wrote {tables_dir / 'paired_comparison_table.tex'}")
    print(f"Wrote {tables_dir / 'runtime_summary.tex'}")
    print(f"Wrote {figures_dir / 'temporal_mad_n30.pdf'}")
    print(f"Wrote {figures_dir / 'temporal_ssim_n30.pdf'}")
    print(f"Wrote {figures_dir / 'qualitative_typical.pdf'} ({typical_clip})")
    if ltx_win_clip is not None:
        print(f"Wrote {figures_dir / 'qualitative_ltx_win.pdf'} ({ltx_win_clip})")
    print(f"Wrote {selection_path}")


if __name__ == "__main__":
    main()
