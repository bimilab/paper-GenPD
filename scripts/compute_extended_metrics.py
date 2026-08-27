#!/usr/bin/env python3
"""Compute CPU-side extended GenPD metrics from saved benchmark artifacts."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
import time
import warnings
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Iterable, Optional

import cv2
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from make_paper_artifacts import _model_name  # noqa: E402
from src.benchmark.metrics import (  # noqa: E402
    align_rollout_frames,
    compute_rollout_quality_metrics,
    read_video_frames_rgb,
)


CONDITIONING_LENGTH = 9
PREDICTION_HORIZON = 8
MAD_TOLERANCE = 1e-5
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


@dataclass(frozen=True)
class ClipRecord:
    """Clip-bank metadata needed for CPU-side evaluation."""

    clip_id: str
    logical_clip_id: str
    town: str
    resolution: str
    width: int
    height: int
    conditioning_video: Path
    ground_truth_video: Path
    conditioning_frames_txt: Path
    ground_truth_frames_txt: Path


@dataclass(frozen=True)
class ModelRun:
    """Saved model run metadata."""

    method: str
    resolution: str
    clip_id: str
    logical_clip_id: str
    result_json: Path
    output_video: Path
    historical_mad: float
    conditioning_length: int
    prediction_horizon: int


@dataclass(frozen=True)
class BaselineOutput:
    """Predicted rollout and timing breakdown for a CPU baseline."""

    frames: np.ndarray
    timing: dict[str, float]


def _logical_clip_id(clip_id: str) -> str:
    """Strip the resolution suffix so paired comparisons can use logical clips."""
    return re.sub(r"_res\d+x\d+$", "", clip_id)


def _resolve_repo_path(value: str | Path) -> Path:
    """Resolve repo-relative paths while preserving absolute/env-var paths."""
    path = Path(os.path.expandvars(str(value))).expanduser()
    if path.is_absolute():
        return path
    return (REPO_ROOT / path).resolve()


def _as_float(value: Any) -> Optional[float]:
    """Parse finite floats from JSON/CSV payloads."""
    if value in (None, ""):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _t_critical_95(n: int) -> float:
    """Return two-sided 95% Student-t critical value for n samples."""
    if n <= 1:
        return 0.0
    return T_CRITICAL_95.get(n - 1, 1.96)


def _mean_std_ci(values: list[float]) -> dict[str, float | int]:
    """Compute mean, sample std, and 95% CI half-width."""
    n = len(values)
    value_mean = mean(values) if values else float("nan")
    value_std = stdev(values) if n > 1 else 0.0
    half_width = _t_critical_95(n) * value_std / math.sqrt(n) if n > 1 else 0.0
    return {
        "n": n,
        "mean": value_mean,
        "std": value_std,
        "ci95_half_width": half_width,
        "ci95_low": value_mean - half_width,
        "ci95_high": value_mean + half_width,
    }


def load_clip_manifest(path: str | Path) -> dict[str, ClipRecord]:
    """Load clip-bank records keyed by exact clip id."""
    resolved = _resolve_repo_path(path)
    records: dict[str, ClipRecord] = {}
    with resolved.open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            clip_id = row["clip_id"]
            records[clip_id] = ClipRecord(
                clip_id=clip_id,
                logical_clip_id=_logical_clip_id(clip_id),
                town=row["town"],
                resolution=row["clip_resolution"],
                width=int(row["resize_width"]),
                height=int(row["resize_height"]),
                conditioning_video=_resolve_repo_path(row["conditioning_video"]),
                ground_truth_video=_resolve_repo_path(row["ground_truth_video"]),
                conditioning_frames_txt=_resolve_repo_path(row["conditioning_frames_txt"]),
                ground_truth_frames_txt=_resolve_repo_path(row["ground_truth_frames_txt"]),
            )
    return records


def discover_model_runs(results_root: str | Path) -> list[ModelRun]:
    """Discover successful saved model runs from result.json files."""
    root = _resolve_repo_path(results_root)
    runs: list[ModelRun] = []
    for result_path in sorted(root.glob("20*/**/result.json")):
        payload = json.loads(result_path.read_text(encoding="utf-8"))
        if payload.get("status") != "success":
            continue
        output_video = payload.get("output_video")
        historical_mad = _as_float(payload.get("aggregate_rollout_mad"))
        clip_id = str(payload.get("clip_id") or result_path.parent.name)
        if not output_video or historical_mad is None:
            continue
        output_path = Path(str(output_video)).expanduser()
        if not output_path.exists():
            output_path = result_path.parent / "generated" / f"{clip_id}__generated.mp4"
        if not output_path.exists():
            raise FileNotFoundError(f"Generated MP4 not found for {result_path}: {output_video}")
        runs.append(
            ModelRun(
                method=_model_name(payload),
                resolution=str(payload.get("clip_resolution") or ""),
                clip_id=clip_id,
                logical_clip_id=_logical_clip_id(clip_id),
                result_json=result_path,
                output_video=output_path,
                historical_mad=historical_mad,
                conditioning_length=int(payload.get("conditioning_length") or CONDITIONING_LENGTH),
                prediction_horizon=int(payload.get("prediction_horizon") or PREDICTION_HORIZON),
            )
        )
    return runs


def _validate_inventory(runs: list[ModelRun], clips: dict[str, ClipRecord]) -> dict[str, Any]:
    """Build inventory facts and fail on missing clip-bank references."""
    missing_clips = sorted({run.clip_id for run in runs if run.clip_id not in clips})
    if missing_clips:
        raise ValueError(f"Model runs reference clip ids missing from clip manifest: {missing_clips}")
    groups: dict[tuple[str, str], set[str]] = defaultdict(set)
    for run in runs:
        groups[(run.method, run.resolution)].add(run.clip_id)
    return {
        "model_runs": len(runs),
        "clip_manifest_rows": len(clips),
        "logical_clip_count": len({clip.logical_clip_id for clip in clips.values()}),
        "model_resolution_groups": len(groups),
        "group_clip_counts": {
            f"{method}|{resolution}": len(clip_ids)
            for (method, resolution), clip_ids in sorted(groups.items())
        },
    }


def _metrics_to_rows(
    *,
    method_type: str,
    method: str,
    resolution: str,
    clip_id: str,
    logical_clip_id: str,
    metrics: dict[str, Any],
    artifact_path: Path,
    runtime_sec: Optional[float] = None,
    historical_mad: Optional[float] = None,
    mad_delta: Optional[float] = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Convert rollout metrics to per-step and per-clip rows."""
    step_rows = []
    for item in metrics["mean_absolute_difference_by_step"]:
        step_rows.append(
            {
                "method_type": method_type,
                "method": method,
                "resolution": resolution,
                "clip_id": clip_id,
                "logical_clip_id": logical_clip_id,
                "prediction_step": item["prediction_step"],
                "mad": item["mad"],
                "ssim": item["ssim"],
                "artifact_path": str(artifact_path),
            }
        )
    clip_row = {
        "method_type": method_type,
        "method": method,
        "resolution": resolution,
        "clip_id": clip_id,
        "logical_clip_id": logical_clip_id,
        "prediction_horizon": metrics["prediction_horizon"],
        "rollout_mad": metrics["aggregate_rollout_mad"],
        "rollout_ssim": metrics["rollout_ssim"],
        "runtime_sec_cpu": runtime_sec if runtime_sec is not None else "",
        "historical_rollout_mad": historical_mad if historical_mad is not None else "",
        "historical_mad_delta": mad_delta if mad_delta is not None else "",
        "artifact_path": str(artifact_path),
    }
    return step_rows, clip_row


def compute_model_rows(
    runs: list[ModelRun],
    clips: dict[str, ClipRecord],
    *,
    mad_tolerance: float = MAD_TOLERANCE,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Compute model MAD/SSIM and enforce the historical MAD hard gate."""
    step_rows: list[dict[str, Any]] = []
    clip_rows: list[dict[str, Any]] = []
    consistency_rows: list[dict[str, Any]] = []
    discrepancies: list[dict[str, Any]] = []

    for run in runs:
        clip = clips[run.clip_id]
        generated = read_video_frames_rgb(run.output_video)
        ground_truth = read_video_frames_rgb(clip.ground_truth_video)
        predicted, aligned_gt = align_rollout_frames(
            generated,
            ground_truth,
            conditioning_length=run.conditioning_length,
            prediction_horizon=run.prediction_horizon,
        )
        metrics = compute_rollout_quality_metrics(predicted, aligned_gt)
        recomputed_mad = float(metrics["aggregate_rollout_mad"])
        delta = recomputed_mad - run.historical_mad
        consistency = {
            "method": run.method,
            "resolution": run.resolution,
            "clip_id": run.clip_id,
            "result_json": str(run.result_json),
            "output_video": str(run.output_video),
            "historical_rollout_mad": run.historical_mad,
            "recomputed_rollout_mad": recomputed_mad,
            "mad_delta": delta,
            "abs_mad_delta": abs(delta),
            "passes_tolerance": abs(delta) <= mad_tolerance,
        }
        consistency_rows.append(consistency)
        if abs(delta) > mad_tolerance:
            discrepancies.append(consistency)

        rows, clip_row = _metrics_to_rows(
            method_type="model",
            method=run.method,
            resolution=run.resolution,
            clip_id=run.clip_id,
            logical_clip_id=run.logical_clip_id,
            metrics=metrics,
            artifact_path=run.output_video,
            historical_mad=run.historical_mad,
            mad_delta=delta,
        )
        step_rows.extend(rows)
        clip_rows.append(clip_row)

    if discrepancies:
        worst = max(discrepancies, key=lambda item: item["abs_mad_delta"])
        raise RuntimeError(
            "Historical MAD consistency check failed before aggregate generation. "
            f"Discrepancies={len(discrepancies)}, worst={worst}."
        )
    return step_rows, clip_rows, consistency_rows


def persistence_rollout(conditioning: np.ndarray, prediction_horizon: int) -> np.ndarray:
    """Repeat the final conditioning frame for every prediction step."""
    if len(conditioning) < 1:
        raise ValueError("Persistence baseline requires at least one conditioning frame.")
    return np.repeat(conditioning[-1:,...], prediction_horizon, axis=0)


def persistence_baseline(conditioning: np.ndarray, prediction_horizon: int) -> BaselineOutput:
    """Run persistence with component timing."""
    started = time.perf_counter()
    frames = persistence_rollout(conditioning, prediction_horizon)
    total = time.perf_counter() - started
    return BaselineOutput(
        frames=frames,
        timing={
            "preprocess_sec": 0.0,
            "motion_estimation_sec": 0.0,
            "flow_transport_sec": 0.0,
            "median_aggregation_sec": 0.0,
            "rollout_synthesis_sec": total,
            "total_algorithm_sec": total,
        },
    )


def farneback_constant_motion_rollout(conditioning: np.ndarray, prediction_horizon: int) -> np.ndarray:
    """Extrapolate final-frame appearance with constant Farneback image-plane flow."""
    if len(conditioning) < 2:
        raise ValueError("Optical-flow baseline requires at least two conditioning frames.")
    previous = conditioning[-2]
    current = conditioning[-1]
    previous_gray = cv2.cvtColor(previous, cv2.COLOR_RGB2GRAY)
    current_gray = cv2.cvtColor(current, cv2.COLOR_RGB2GRAY)
    flow = _farneback_flow(previous_gray, current_gray)
    return warp_constant_flow(current, flow, prediction_horizon)


def farneback_two_frame_baseline(conditioning: np.ndarray, prediction_horizon: int) -> BaselineOutput:
    """Run the diagnostic final-two-frame Farneback baseline with component timing."""
    if len(conditioning) < 2:
        raise ValueError("2-frame Farneback requires at least two conditioning frames.")
    previous = conditioning[-2]
    current = conditioning[-1]
    start = time.perf_counter()
    previous_gray = cv2.cvtColor(previous, cv2.COLOR_RGB2GRAY)
    current_gray = cv2.cvtColor(current, cv2.COLOR_RGB2GRAY)
    preprocess_sec = time.perf_counter() - start

    start = time.perf_counter()
    flow = _farneback_flow(previous_gray, current_gray)
    motion_sec = time.perf_counter() - start

    start = time.perf_counter()
    frames = warp_constant_flow(current, flow, prediction_horizon)
    rollout_sec = time.perf_counter() - start
    total = preprocess_sec + motion_sec + rollout_sec
    return BaselineOutput(
        frames=frames,
        timing={
            "preprocess_sec": preprocess_sec,
            "motion_estimation_sec": motion_sec,
            "flow_transport_sec": 0.0,
            "median_aggregation_sec": 0.0,
            "rollout_synthesis_sec": rollout_sec,
            "total_algorithm_sec": total,
        },
    )


def _farneback_flow(previous_gray: np.ndarray, current_gray: np.ndarray) -> np.ndarray:
    """Estimate dense optical flow from previous to current using fixed Farneback settings."""
    return cv2.calcOpticalFlowFarneback(
        previous_gray,
        current_gray,
        None,
        pyr_scale=0.5,
        levels=3,
        winsize=21,
        iterations=5,
        poly_n=7,
        poly_sigma=1.5,
        flags=0,
    )


def _sample_flow(flow: np.ndarray, coords_x: np.ndarray, coords_y: np.ndarray) -> np.ndarray:
    """Bilinearly sample a 2-channel flow field at floating-point coordinates."""
    sampled_x = cv2.remap(
        flow[..., 0],
        coords_x.astype(np.float32),
        coords_y.astype(np.float32),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    sampled_y = cv2.remap(
        flow[..., 1],
        coords_x.astype(np.float32),
        coords_y.astype(np.float32),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return np.stack([sampled_x, sampled_y], axis=-1)


def _in_bounds(coords_x: np.ndarray, coords_y: np.ndarray, width: int, height: int) -> np.ndarray:
    """Return true for coordinates inside the image domain."""
    return (coords_x >= 0) & (coords_x <= width - 1) & (coords_y >= 0) & (coords_y <= height - 1)


def _bilinear_splat_flow(
    coords_x: np.ndarray,
    coords_y: np.ndarray,
    values: np.ndarray,
    valid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Bilinearly splat carried velocity values onto the integer image grid.

    Collisions are resolved by deterministic weighted averaging within this
    single transported candidate. Holes remain invalid so the cross-history
    median can ignore them.
    """
    height, width = valid.shape
    sums = np.zeros((height, width, 2), dtype=np.float64)
    weights = np.zeros((height, width), dtype=np.float64)

    finite = valid & np.isfinite(coords_x) & np.isfinite(coords_y)
    finite &= np.isfinite(values[..., 0]) & np.isfinite(values[..., 1])
    if not np.any(finite):
        empty = np.full((height, width, 2), np.nan, dtype=np.float32)
        return empty, np.zeros((height, width), dtype=bool)

    x = coords_x[finite]
    y = coords_y[finite]
    v = values[finite]
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)

    for dx in (0, 1):
        for dy in (0, 1):
            xi = x0 + dx
            yi = y0 + dy
            inside = (xi >= 0) & (xi < width) & (yi >= 0) & (yi < height)
            if not np.any(inside):
                continue
            wx = 1.0 - np.abs(x - xi)
            wy = 1.0 - np.abs(y - yi)
            weight = wx * wy
            inside &= weight > 0.0
            if not np.any(inside):
                continue
            np.add.at(sums[..., 0], (yi[inside], xi[inside]), v[inside, 0] * weight[inside])
            np.add.at(sums[..., 1], (yi[inside], xi[inside]), v[inside, 1] * weight[inside])
            np.add.at(weights, (yi[inside], xi[inside]), weight[inside])

    splatted = np.full((height, width, 2), np.nan, dtype=np.float32)
    has_value = weights > 0.0
    splatted[has_value, 0] = (sums[has_value, 0] / weights[has_value]).astype(np.float32)
    splatted[has_value, 1] = (sums[has_value, 1] / weights[has_value]).astype(np.float32)
    return splatted, has_value


def transport_flow_to_final_coordinates(
    flows: list[np.ndarray],
    source_flow_index: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Transport one earlier flow into the coordinate system of the final conditioning frame.

    ``flows[i]`` is a dense image-plane displacement field from conditioning frame
    ``I_i`` to ``I_{i+1}`` in the coordinate system of ``I_i``. The returned
    candidate starts from every source-frame pixel ``p_i``, carries the velocity
    estimate ``F_i(p_i)``, follows the observed forward trajectory
    ``p_{k+1} = p_k + F_k(p_k)`` through the final conditioning frame, and
    bilinearly splats the carried velocity onto the final-frame pixel grid.

    Collisions within one transported candidate are resolved by weighted
    averaging. Holes and out-of-frame trajectories are marked invalid and
    excluded from the per-pixel median. No future or ground-truth frames are
    read.
    """
    if not 0 <= source_flow_index < len(flows):
        raise ValueError(f"source_flow_index out of range: {source_flow_index}")
    height, width = flows[0].shape[:2]
    grid_x, grid_y = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    coords_x = grid_x.copy()
    coords_y = grid_y.copy()
    candidate_values = flows[source_flow_index].astype(np.float32).copy()
    valid = np.isfinite(candidate_values[..., 0]) & np.isfinite(candidate_values[..., 1])

    # Advect source-frame pixels forward through every observed transition
    # needed to reach the final conditioning frame.
    for index in range(source_flow_index, len(flows)):
        valid &= _in_bounds(coords_x, coords_y, width, height)
        sampled = _sample_flow(flows[index], coords_x, coords_y)
        finite = np.isfinite(sampled[..., 0]) & np.isfinite(sampled[..., 1])
        valid &= finite
        coords_x = coords_x + np.nan_to_num(sampled[..., 0], nan=0.0)
        coords_y = coords_y + np.nan_to_num(sampled[..., 1], nan=0.0)

    valid &= _in_bounds(coords_x, coords_y, width, height)
    return _bilinear_splat_flow(coords_x, coords_y, candidate_values, valid)


def transported_flow_stack(flows: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Transport all observed transition flows to the final-frame coordinate system.

    Each of the eight transition flows starts in its own source-frame coordinate
    system. Earlier flows are backtraced/transported so their vectors are
    represented at final-frame pixels before aggregation. Invalid transported
    candidates are represented as NaNs and ignored by the median step.
    """
    if not flows:
        raise ValueError("At least one flow is required.")
    transported: list[np.ndarray] = []
    valid_masks: list[np.ndarray] = []
    for index in range(len(flows)):
        candidate, valid = transport_flow_to_final_coordinates(flows, index)
        transported.append(candidate)
        valid_masks.append(valid)
    return np.stack(transported, axis=0), np.stack(valid_masks, axis=0)


def median_velocity_from_transported_stack(
    stack: np.ndarray,
    valid_stack: np.ndarray,
    fallback_flow: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Take a per-pixel median over final-coordinate velocity candidates.

    Pixels with no valid transported history candidate use a deterministic zero
    velocity, equivalent to persistence in disoccluded or otherwise unassigned
    final-frame regions.
    """
    valid_counts = valid_stack.sum(axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        velocity = np.nanmedian(stack, axis=0).astype(np.float32)
    velocity[valid_counts == 0] = 0.0
    return velocity, valid_counts.astype(np.int16)


def transported_median_velocity(flows: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate all observed transition flows as a final-frame velocity field."""
    stack, valid_stack = transported_flow_stack(flows)
    return median_velocity_from_transported_stack(stack, valid_stack, flows[-1])


def farneback_history_baseline(conditioning: np.ndarray, prediction_horizon: int) -> BaselineOutput:
    """Run the 9-frame transported-median Farneback baseline.

    The baseline uses exactly the nine conditioning frames. It estimates dense
    Farneback flow for all eight observed transitions, transports each flow into
    the final-frame coordinate system, takes a per-pixel median over valid
    transported velocities, and extrapolates from the final conditioning frame
    with constant image-plane velocity.
    """
    if len(conditioning) != CONDITIONING_LENGTH:
        raise ValueError(f"History Farneback requires exactly {CONDITIONING_LENGTH} conditioning frames.")
    start = time.perf_counter()
    gray_frames = [cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) for frame in conditioning]
    preprocess_sec = time.perf_counter() - start

    start = time.perf_counter()
    flows = [_farneback_flow(gray_frames[index], gray_frames[index + 1]) for index in range(len(gray_frames) - 1)]
    motion_sec = time.perf_counter() - start

    start = time.perf_counter()
    stack, valid_stack = transported_flow_stack(flows)
    transport_sec = time.perf_counter() - start

    start = time.perf_counter()
    velocity, _ = median_velocity_from_transported_stack(stack, valid_stack, flows[-1])
    median_sec = time.perf_counter() - start

    start = time.perf_counter()
    frames = warp_constant_flow(conditioning[-1], velocity, prediction_horizon)
    rollout_sec = time.perf_counter() - start
    total = preprocess_sec + motion_sec + transport_sec + median_sec + rollout_sec
    return BaselineOutput(
        frames=frames,
        timing={
            "preprocess_sec": preprocess_sec,
            "motion_estimation_sec": motion_sec,
            "flow_transport_sec": transport_sec,
            "median_aggregation_sec": median_sec,
            "rollout_synthesis_sec": rollout_sec,
            "total_algorithm_sec": total,
        },
    )


def warp_constant_flow(current: np.ndarray, flow: np.ndarray, prediction_horizon: int) -> np.ndarray:
    """Warp current RGB frame forward using source = destination - k * flow remapping."""
    height, width = current.shape[:2]
    grid_x, grid_y = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    predictions = []
    for step in range(1, prediction_horizon + 1):
        map_x = grid_x - (flow[..., 0].astype(np.float32) * step)
        map_y = grid_y - (flow[..., 1].astype(np.float32) * step)
        predictions.append(
            cv2.remap(
                current,
                map_x,
                map_y,
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
        )
    return np.stack(predictions, axis=0).astype(np.uint8)


def compute_baseline_rows(clips: dict[str, ClipRecord]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Compute persistence and optical-flow baseline rows."""
    step_rows: list[dict[str, Any]] = []
    clip_rows: list[dict[str, Any]] = []
    for clip in sorted(clips.values(), key=lambda item: item.clip_id):
        conditioning = read_video_frames_rgb(clip.conditioning_video)
        ground_truth = read_video_frames_rgb(clip.ground_truth_video)
        if len(conditioning) != CONDITIONING_LENGTH or len(ground_truth) != PREDICTION_HORIZON:
            raise ValueError(
                f"Unexpected clip-bank frame counts for {clip.clip_id}: "
                f"conditioning={len(conditioning)}, gt={len(ground_truth)}."
            )

        baseline_specs = [
            ("Persistence", lambda frames, horizon: persistence_baseline(frames, horizon).frames),
            ("Farneback Flow", lambda frames, horizon: farneback_two_frame_baseline(frames, horizon).frames),
            ("History Farneback", lambda frames, horizon: farneback_history_baseline(frames, horizon).frames),
        ]
        for method, builder in baseline_specs:
            started = time.perf_counter()
            predicted = builder(conditioning, PREDICTION_HORIZON)
            runtime_sec = time.perf_counter() - started
            if predicted.shape != ground_truth.shape:
                raise ValueError(
                    f"Baseline shape mismatch for {method} {clip.clip_id}: "
                    f"predicted={predicted.shape}, gt={ground_truth.shape}."
                )
            metrics = compute_rollout_quality_metrics(predicted, ground_truth)
            rows, clip_row = _metrics_to_rows(
                method_type="baseline",
                method=method,
                resolution=clip.resolution,
                clip_id=clip.clip_id,
                logical_clip_id=clip.logical_clip_id,
                metrics=metrics,
                artifact_path=clip.conditioning_video,
                runtime_sec=runtime_sec,
            )
            step_rows.extend(rows)
            clip_rows.append(clip_row)
    return step_rows, clip_rows


def compute_baseline_and_runtime_rows(
    clips: dict[str, ClipRecord],
    *,
    runtime_repeats: int = 50,
    runtime_warmups: int = 5,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Compute CPU baseline metrics plus component runtime measurements."""
    step_rows: list[dict[str, Any]] = []
    clip_rows: list[dict[str, Any]] = []
    runtime_rows: list[dict[str, Any]] = []
    baseline_specs = [
        ("Persistence", persistence_baseline),
        ("Farneback Flow (2-frame diagnostic)", farneback_two_frame_baseline),
        ("History Farneback (9-frame transported median)", farneback_history_baseline),
    ]

    for clip in sorted(clips.values(), key=lambda item: item.clip_id):
        decode_started = time.perf_counter()
        conditioning = read_video_frames_rgb(clip.conditioning_video)
        ground_truth = read_video_frames_rgb(clip.ground_truth_video)
        decode_sec = time.perf_counter() - decode_started
        if len(conditioning) != CONDITIONING_LENGTH or len(ground_truth) != PREDICTION_HORIZON:
            raise ValueError(
                f"Unexpected clip-bank frame counts for {clip.clip_id}: "
                f"conditioning={len(conditioning)}, gt={len(ground_truth)}."
            )

        for method, builder in baseline_specs:
            for _ in range(runtime_warmups):
                builder(conditioning, PREDICTION_HORIZON)

            measurements: list[dict[str, float]] = []
            output = builder(conditioning, PREDICTION_HORIZON)
            measurements.append(output.timing)
            for _ in range(max(0, runtime_repeats - 1)):
                measurements.append(builder(conditioning, PREDICTION_HORIZON).timing)

            if output.frames.shape != ground_truth.shape:
                raise ValueError(
                    f"Baseline shape mismatch for {method} {clip.clip_id}: "
                    f"predicted={output.frames.shape}, gt={ground_truth.shape}."
                )
            metrics = compute_rollout_quality_metrics(output.frames, ground_truth)
            rows, clip_row = _metrics_to_rows(
                method_type="baseline",
                method=method,
                resolution=clip.resolution,
                clip_id=clip.clip_id,
                logical_clip_id=clip.logical_clip_id,
                metrics=metrics,
                artifact_path=clip.conditioning_video,
                runtime_sec=output.timing["total_algorithm_sec"],
            )
            step_rows.extend(rows)
            clip_rows.append(clip_row)

            component_names = [
                "preprocess_sec",
                "motion_estimation_sec",
                "flow_transport_sec",
                "median_aggregation_sec",
                "rollout_synthesis_sec",
                "total_algorithm_sec",
            ]
            runtime_row: dict[str, Any] = {
                "method": method,
                "resolution": clip.resolution,
                "clip_id": clip.clip_id,
                "logical_clip_id": clip.logical_clip_id,
                "runtime_repeats": len(measurements),
                "runtime_warmups": runtime_warmups,
                "opencv_threads": cv2.getNumThreads(),
                "decode_sec": decode_sec,
            }
            for component in component_names:
                values = [item[component] for item in measurements]
                runtime_row[f"{component}_mean"] = mean(values)
                runtime_row[f"{component}_std"] = stdev(values) if len(values) > 1 else 0.0
                runtime_row[f"{component}_median"] = float(np.median(values))
                runtime_row[f"{component}_min"] = min(values)
                runtime_row[f"{component}_max"] = max(values)
            runtime_rows.append(runtime_row)

    return step_rows, clip_rows, runtime_rows


def aggregate_clip_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate per-clip rows by method and resolution."""
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["method_type"], row["method"], row["resolution"])].append(row)

    aggregate: list[dict[str, Any]] = []
    for (method_type, method, resolution), group in sorted(grouped.items()):
        mad_stats = _mean_std_ci([float(row["rollout_mad"]) for row in group])
        ssim_stats = _mean_std_ci([float(row["rollout_ssim"]) for row in group])
        runtime_values = [
            float(row["runtime_sec_cpu"])
            for row in group
            if row.get("runtime_sec_cpu") not in (None, "")
        ]
        runtime_stats = _mean_std_ci(runtime_values) if runtime_values else None
        aggregate.append(
            {
                "method_type": method_type,
                "method": method,
                "resolution": resolution,
                "n": mad_stats["n"],
                "mad_mean": mad_stats["mean"],
                "mad_std": mad_stats["std"],
                "mad_ci95_half_width": mad_stats["ci95_half_width"],
                "mad_ci95_low": mad_stats["ci95_low"],
                "mad_ci95_high": mad_stats["ci95_high"],
                "ssim_mean": ssim_stats["mean"],
                "ssim_std": ssim_stats["std"],
                "ssim_ci95_half_width": ssim_stats["ci95_half_width"],
                "ssim_ci95_low": ssim_stats["ci95_low"],
                "ssim_ci95_high": ssim_stats["ci95_high"],
                "cpu_runtime_sec_mean": runtime_stats["mean"] if runtime_stats else "",
                "cpu_runtime_sec_std": runtime_stats["std"] if runtime_stats else "",
            }
        )
    return aggregate


def paired_comparisons(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compute paired model-vs-baseline differences by exact clip id."""
    by_key = {
        (row["method"], row["resolution"], row["clip_id"]): row
        for row in rows
    }
    model_methods = sorted({row["method"] for row in rows if row["method_type"] == "model"})
    baseline_methods = [
        "Persistence",
        "Farneback Flow",
        "Farneback Flow (2-frame diagnostic)",
        "History Farneback",
        "History Farneback (9-frame transported median)",
    ]
    resolutions = sorted({row["resolution"] for row in rows})
    output: list[dict[str, Any]] = []

    for model in model_methods:
        for baseline in baseline_methods:
            for resolution in resolutions:
                clip_ids = sorted(
                    row["clip_id"]
                    for row in rows
                    if row["method_type"] == "model"
                    and row["method"] == model
                    and row["resolution"] == resolution
                    and (baseline, resolution, row["clip_id"]) in by_key
                )
                if not clip_ids:
                    continue
                mad_diffs = []
                ssim_diffs = []
                mad_wins = 0
                ssim_wins = 0
                for clip_id in clip_ids:
                    model_row = by_key[(model, resolution, clip_id)]
                    baseline_row = by_key[(baseline, resolution, clip_id)]
                    mad_diff = float(model_row["rollout_mad"]) - float(baseline_row["rollout_mad"])
                    ssim_diff = float(model_row["rollout_ssim"]) - float(baseline_row["rollout_ssim"])
                    mad_diffs.append(mad_diff)
                    ssim_diffs.append(ssim_diff)
                    if mad_diff < 0:
                        mad_wins += 1
                    if ssim_diff > 0:
                        ssim_wins += 1

                for metric, diffs, wins, better, definition in [
                    ("MAD", mad_diffs, mad_wins, "lower", "model_minus_baseline; negative favors model"),
                    ("SSIM", ssim_diffs, ssim_wins, "higher", "model_minus_baseline; positive favors model"),
                ]:
                    stats = _mean_std_ci(diffs)
                    output.append(
                        {
                            "model": model,
                            "baseline": baseline,
                            "resolution": resolution,
                            "metric": metric,
                            "n": stats["n"],
                            "mean_difference": stats["mean"],
                            "std_difference": stats["std"],
                            "ci95_half_width": stats["ci95_half_width"],
                            "ci95_low": stats["ci95_low"],
                            "ci95_high": stats["ci95_high"],
                            "model_wins": wins,
                            "better": better,
                            "difference_definition": definition,
                            "clip_ids": ";".join(clip_ids),
                        }
                    )
    return output


def codec_effect_rows(clips: dict[str, ClipRecord]) -> list[dict[str, Any]]:
    """Compare resized source PNG GT frames against decoded GT MP4 frames."""
    rows: list[dict[str, Any]] = []
    for clip in sorted(clips.values(), key=lambda item: item.clip_id):
        decoded_gt = read_video_frames_rgb(clip.ground_truth_video)
        source_paths = [Path(line) for line in clip.ground_truth_frames_txt.read_text(encoding="utf-8").splitlines()]
        if len(source_paths) != len(decoded_gt):
            raise ValueError(
                f"Codec diagnostic frame-count mismatch for {clip.clip_id}: "
                f"source={len(source_paths)}, decoded_gt={len(decoded_gt)}."
            )
        resized_source_frames = []
        for path in source_paths:
            bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(f"Failed to read source GT frame for codec diagnostic: {path}")
            resized = cv2.resize(bgr, (clip.width, clip.height), interpolation=cv2.INTER_AREA)
            resized_source_frames.append(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))
        source_gt = np.stack(resized_source_frames, axis=0).astype(np.uint8)
        metrics = compute_rollout_quality_metrics(decoded_gt, source_gt)
        for item in metrics["mean_absolute_difference_by_step"]:
            rows.append(
                {
                    "resolution": clip.resolution,
                    "clip_id": clip.clip_id,
                    "logical_clip_id": clip.logical_clip_id,
                    "prediction_step": item["prediction_step"],
                    "mad": item["mad"],
                    "ssim": item["ssim"],
                    "source": "resized_source_png_gt",
                    "target": "decoded_ground_truth_mp4",
                    "ground_truth_video": str(clip.ground_truth_video),
                    "ground_truth_frames_txt": str(clip.ground_truth_frames_txt),
                }
            )
    return rows


def aggregate_codec_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate codec-effect rows by resolution."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["resolution"]].append(row)
    output = []
    for resolution, group in sorted(grouped.items()):
        mad_stats = _mean_std_ci([float(row["mad"]) for row in group])
        ssim_stats = _mean_std_ci([float(row["ssim"]) for row in group])
        output.append(
            {
                "resolution": resolution,
                "n_frames": mad_stats["n"],
                "mad_mean": mad_stats["mean"],
                "mad_std": mad_stats["std"],
                "mad_ci95_half_width": mad_stats["ci95_half_width"],
                "ssim_mean": ssim_stats["mean"],
                "ssim_std": ssim_stats["std"],
                "ssim_ci95_half_width": ssim_stats["ci95_half_width"],
            }
        )
    return output


def aggregate_runtime_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate per-clip runtime breakdown rows by method and resolution."""
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["method"], row["resolution"])].append(row)
    output: list[dict[str, Any]] = []
    components = [
        "preprocess_sec",
        "motion_estimation_sec",
        "flow_transport_sec",
        "median_aggregation_sec",
        "rollout_synthesis_sec",
        "total_algorithm_sec",
    ]
    for (method, resolution), group in sorted(grouped.items()):
        aggregate: dict[str, Any] = {
            "method": method,
            "resolution": resolution,
            "n_clips": len(group),
            "runtime_repeats_per_clip": group[0]["runtime_repeats"],
            "runtime_warmups": group[0]["runtime_warmups"],
            "opencv_threads": group[0]["opencv_threads"],
        }
        decode_values = [float(row["decode_sec"]) for row in group]
        aggregate["decode_sec_mean"] = mean(decode_values)
        aggregate["decode_sec_std"] = stdev(decode_values) if len(decode_values) > 1 else 0.0
        for component in components:
            values = [float(row[f"{component}_mean"]) for row in group]
            medians = [float(row[f"{component}_median"]) for row in group]
            aggregate[f"{component}_mean"] = mean(values)
            aggregate[f"{component}_std"] = stdev(values) if len(values) > 1 else 0.0
            aggregate[f"{component}_median_of_clip_medians"] = float(np.median(medians))
            aggregate[f"{component}_min"] = min(float(row[f"{component}_min"]) for row in group)
            aggregate[f"{component}_max"] = max(float(row[f"{component}_max"]) for row in group)
        output.append(aggregate)
    return output


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: Optional[list[str]] = None) -> None:
    """Write rows to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON payload."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    """Build CLI parser."""
    parser = argparse.ArgumentParser(description="Compute extended CPU-side GenPD metrics from saved artifacts.")
    parser.add_argument("--results-root", default="results", help="Top-level results directory.")
    parser.add_argument("--clip-manifest", default="manifests/clips/clip_manifest.csv", help="Clip manifest CSV.")
    parser.add_argument("--out-dir", default="outputs/tables", help="Output directory for extended metric artifacts.")
    parser.add_argument("--mad-tolerance", type=float, default=MAD_TOLERANCE, help="Historical MAD consistency tolerance.")
    parser.add_argument("--baselines-only", action="store_true", help="Evaluate only CPU baselines; do not require model results.")
    parser.add_argument("--runtime-repeats", type=int, default=50, help="Runtime repeats per clip for CPU baselines.")
    parser.add_argument("--runtime-warmups", type=int, default=5, help="Runtime warm-up calls per clip for CPU baselines.")
    return parser


def main() -> None:
    """CLI entry point."""
    args = build_parser().parse_args()
    out_dir = _resolve_repo_path(args.out_dir)
    clips = load_clip_manifest(args.clip_manifest)
    runs = [] if args.baselines_only else discover_model_runs(args.results_root)
    inventory = _validate_inventory(runs, clips) if runs else {
        "model_runs": 0,
        "clip_manifest_rows": len(clips),
        "logical_clip_count": len({clip.logical_clip_id for clip in clips.values()}),
        "model_resolution_groups": 0,
        "group_clip_counts": {},
    }

    if args.baselines_only:
        model_step_rows, model_clip_rows, consistency_rows = [], [], []
    else:
        model_step_rows, model_clip_rows, consistency_rows = compute_model_rows(
            runs,
            clips,
            mad_tolerance=args.mad_tolerance,
        )
    baseline_step_rows, baseline_clip_rows, runtime_rows = compute_baseline_and_runtime_rows(
        clips,
        runtime_repeats=args.runtime_repeats,
        runtime_warmups=args.runtime_warmups,
    )
    per_step_rows = model_step_rows + baseline_step_rows
    per_clip_rows = model_clip_rows + baseline_clip_rows
    aggregate_rows = aggregate_clip_rows(per_clip_rows)
    paired_rows = paired_comparisons(per_clip_rows)
    codec_rows = codec_effect_rows(clips)
    codec_aggregate_rows = aggregate_codec_rows(codec_rows)
    runtime_aggregate_rows = aggregate_runtime_rows(runtime_rows)

    if consistency_rows:
        write_csv(out_dir / "historical_mad_consistency.csv", consistency_rows)
    write_csv(out_dir / "extended_metrics_per_step.csv", per_step_rows)
    write_csv(out_dir / "extended_metrics_per_clip.csv", per_clip_rows)
    write_csv(out_dir / "extended_metrics_aggregate.csv", aggregate_rows)
    write_csv(out_dir / "paired_baseline_comparisons.csv", paired_rows)
    write_csv(out_dir / "cpu_baseline_runtime_per_clip.csv", runtime_rows)
    write_csv(out_dir / "cpu_baseline_runtime_aggregate.csv", runtime_aggregate_rows)
    write_csv(out_dir / "codec_effect.csv", codec_rows)
    write_csv(out_dir / "codec_effect_aggregate.csv", codec_aggregate_rows)
    write_json(
        out_dir / "extended_metrics_summary.json",
        {
            "inventory": inventory,
            "historical_mad_tolerance": args.mad_tolerance,
            "historical_mad_max_abs_delta": max(float(row["abs_mad_delta"]) for row in consistency_rows)
            if consistency_rows
            else None,
            "outputs": {
                "historical_mad_consistency": str(out_dir / "historical_mad_consistency.csv")
                if consistency_rows
                else "",
                "per_step": str(out_dir / "extended_metrics_per_step.csv"),
                "per_clip": str(out_dir / "extended_metrics_per_clip.csv"),
                "aggregate": str(out_dir / "extended_metrics_aggregate.csv"),
                "paired": str(out_dir / "paired_baseline_comparisons.csv"),
                "cpu_runtime_per_clip": str(out_dir / "cpu_baseline_runtime_per_clip.csv"),
                "cpu_runtime_aggregate": str(out_dir / "cpu_baseline_runtime_aggregate.csv"),
                "codec_effect": str(out_dir / "codec_effect.csv"),
                "codec_effect_aggregate": str(out_dir / "codec_effect_aggregate.csv"),
            },
        },
    )

    print(f"Model runs: {inventory['model_runs']}")
    print(f"Clip manifest rows: {inventory['clip_manifest_rows']}")
    print(f"Logical clips: {inventory['logical_clip_count']}")
    if consistency_rows:
        print(f"Historical MAD max abs delta: {max(float(row['abs_mad_delta']) for row in consistency_rows):.8g}")
    else:
        print("Historical MAD max abs delta: n/a (baselines-only run)")
    print(f"Per-step rows: {len(per_step_rows)}")
    print(f"Per-clip rows: {len(per_clip_rows)}")
    print(f"Aggregate rows: {len(aggregate_rows)}")
    print(f"Paired comparison rows: {len(paired_rows)}")
    print(f"Runtime rows: {len(runtime_rows)}")
    print(f"Codec diagnostic rows: {len(codec_rows)}")
    print(f"Wrote extended outputs under: {out_dir}")


if __name__ == "__main__":
    main()
