"""Metrics helpers for benchmark timing and simple frame-wise comparisons."""

from __future__ import annotations

import time
from contextlib import ContextDecorator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np
from skimage.metrics import structural_similarity


@dataclass
class TimerResult:
    """Simple wall-clock timer result."""

    elapsed_sec: float


class Timer(ContextDecorator):
    """Context manager for wall-clock timing."""

    def __enter__(self) -> "Timer":
        self._start = time.perf_counter()
        self.result = TimerResult(elapsed_sec=0.0)
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.result = TimerResult(elapsed_sec=time.perf_counter() - self._start)


def compute_timing_metrics(total_time_sec: float, num_frames: int) -> dict[str, float]:
    """Compute timing-derived metrics for a benchmark run."""
    if num_frames <= 0 or total_time_sec <= 0:
        return {"total_time_sec": total_time_sec, "time_per_frame_ms": 0.0, "fps_equivalent": 0.0}
    time_per_frame_ms = (total_time_sec / num_frames) * 1000.0
    fps_equivalent = num_frames / total_time_sec
    return {
        "total_time_sec": total_time_sec,
        "time_per_frame_ms": time_per_frame_ms,
        "fps_equivalent": fps_equivalent,
    }


def compute_rollout_timing_metrics(total_time_sec: float, prediction_horizon: int) -> dict[str, float]:
    """Compute timing metrics over predicted rollout frames only."""
    if prediction_horizon <= 0 or total_time_sec <= 0:
        return {
            "rollout_sec_per_frame": 0.0,
            "rollout_time_per_frame_ms": 0.0,
            "rollout_fps_equivalent": 0.0,
        }
    sec_per_frame = total_time_sec / prediction_horizon
    return {
        "rollout_sec_per_frame": sec_per_frame,
        "rollout_time_per_frame_ms": sec_per_frame * 1000.0,
        "rollout_fps_equivalent": prediction_horizon / total_time_sec,
    }


def read_video_frames(video_path: str | Path) -> np.ndarray:
    """Load an MP4 or image sequence into a ``frames x height x width x channels`` array."""
    reader = imageio.get_reader(str(video_path))
    try:
        frames = [np.asarray(frame) for frame in reader]
    finally:
        reader.close()
    if not frames:
        raise ValueError(f"No frames found in {video_path}")
    return np.stack(frames, axis=0)


def read_video_frames_rgb(video_path: str | Path) -> np.ndarray:
    """Load video frames as decoded uint8 RGB arrays."""
    frames = read_video_frames(video_path)
    if frames.ndim != 4 or frames.shape[-1] < 3:
        raise ValueError(f"Expected RGB-like video frames in {video_path}, got shape={frames.shape}.")
    frames = frames[..., :3]
    if frames.dtype != np.uint8:
        frames = np.clip(frames, 0, 255).astype(np.uint8)
    return frames


def align_rollout_frames(
    generated_frames: np.ndarray,
    ground_truth_frames: np.ndarray,
    *,
    conditioning_length: int,
    prediction_horizon: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Align generated future frames with future GT according to the rollout protocol."""
    if conditioning_length < 0:
        raise ValueError("conditioning_length must be non-negative.")
    if prediction_horizon <= 0:
        raise ValueError("prediction_horizon must be positive.")

    available_generated = len(generated_frames) - conditioning_length
    if available_generated < prediction_horizon:
        raise ValueError(
            "Generated video does not contain the requested rollout frames. "
            f"Requested horizon={prediction_horizon}, available generated future frames={available_generated}."
        )
    if len(ground_truth_frames) < prediction_horizon:
        raise ValueError(
            "Ground-truth video does not contain the requested rollout frames. "
            f"Requested horizon={prediction_horizon}, available ground-truth frames={len(ground_truth_frames)}."
        )

    predicted = generated_frames[conditioning_length : conditioning_length + prediction_horizon]
    ground_truth = ground_truth_frames[:prediction_horizon]
    if predicted.shape != ground_truth.shape:
        raise ValueError(
            "Generated rollout and ground-truth videos must have matching frame shapes for evaluation. "
            f"Generated shape={predicted.shape}, ground truth shape={ground_truth.shape}."
        )
    return predicted, ground_truth


def mean_absolute_difference(predicted: np.ndarray, ground_truth: np.ndarray) -> float:
    """Compute mean absolute RGB difference for two decoded uint8 frames or frame stacks."""
    if predicted.shape != ground_truth.shape:
        raise ValueError(f"MAD shape mismatch: predicted={predicted.shape}, ground_truth={ground_truth.shape}.")
    diff = np.abs(predicted.astype(np.float32) - ground_truth.astype(np.float32))
    return float(diff.mean())


def rgb_structural_similarity(predicted: np.ndarray, ground_truth: np.ndarray) -> float:
    """Compute RGB SSIM using the benchmark's explicit skimage definition."""
    if predicted.shape != ground_truth.shape:
        raise ValueError(f"SSIM shape mismatch: predicted={predicted.shape}, ground_truth={ground_truth.shape}.")
    return float(
        structural_similarity(
            ground_truth,
            predicted,
            channel_axis=2,
            data_range=255,
        )
    )


def compute_rollout_quality_metrics(
    predicted_frames: np.ndarray,
    ground_truth_frames: np.ndarray,
) -> dict[str, Any]:
    """Compute per-step and aggregate MAD/SSIM for aligned rollout frames."""
    if predicted_frames.shape != ground_truth_frames.shape:
        raise ValueError(
            "Predicted and ground-truth rollouts must have matching shapes. "
            f"Predicted={predicted_frames.shape}, ground_truth={ground_truth_frames.shape}."
        )
    if predicted_frames.ndim != 4 or predicted_frames.shape[-1] != 3:
        raise ValueError(f"Expected rollout frames shaped NxHxWx3, got {predicted_frames.shape}.")

    per_step: list[dict[str, float | int]] = []
    for index, (predicted, ground_truth) in enumerate(zip(predicted_frames, ground_truth_frames), start=1):
        per_step.append(
            {
                "prediction_step": index,
                "mad": mean_absolute_difference(predicted, ground_truth),
                "ssim": rgb_structural_similarity(predicted, ground_truth),
            }
        )

    mad_values = [float(item["mad"]) for item in per_step]
    ssim_values = [float(item["ssim"]) for item in per_step]
    return {
        "prediction_horizon": len(per_step),
        "mean_absolute_difference_per_frame": mad_values,
        "structural_similarity_per_frame": ssim_values,
        "mean_absolute_difference_by_step": per_step,
        "aggregate_rollout_mad": mean_absolute_difference(predicted_frames, ground_truth_frames),
        "rollout_ssim": float(np.mean(ssim_values)),
    }


def compute_framewise_absolute_difference(
    generated_video: str | Path,
    ground_truth_video: str | Path,
    *,
    conditioning_length: int = 0,
    prediction_horizon: int | None = None,
) -> dict[str, Any]:
    """Compute rollout MAD by aligning generated future frames to future GT."""
    if conditioning_length < 0:
        raise ValueError("conditioning_length must be non-negative.")

    generated = read_video_frames(generated_video).astype(np.float32)
    ground_truth = read_video_frames(ground_truth_video).astype(np.float32)

    available_generated = len(generated) - conditioning_length
    if available_generated <= 0:
        raise ValueError(
            "Generated video does not contain any rollout frames after the conditioning prefix. "
            f"Generated frames={len(generated)}, conditioning_length={conditioning_length}."
        )

    requested_horizon = prediction_horizon or min(available_generated, len(ground_truth))
    if requested_horizon <= 0:
        raise ValueError("prediction_horizon must be positive.")

    frame_count = min(available_generated, len(ground_truth), requested_horizon)
    if frame_count != requested_horizon:
        raise ValueError(
            "Generated and ground-truth videos do not contain the requested rollout length. "
            f"Requested horizon={requested_horizon}, available generated future frames={available_generated}, "
            f"available ground-truth frames={len(ground_truth)}."
        )

    generated = generated[conditioning_length:conditioning_length + frame_count]
    ground_truth = ground_truth[:frame_count]

    if generated.shape != ground_truth.shape:
        raise ValueError(
            "Generated rollout and ground-truth videos must have matching frame shapes for evaluation. "
            f"Generated shape={generated.shape}, ground truth shape={ground_truth.shape}."
        )

    diff = np.abs(generated - ground_truth)
    per_frame_mad = diff.mean(axis=(1, 2, 3))
    per_step = [
        {
            "prediction_step": index + 1,
            "generated_frame_index": conditioning_length + index,
            "ground_truth_frame_index": index,
            "generated_benchmark_frame": conditioning_length + index + 1,
            "ground_truth_benchmark_frame": conditioning_length + index + 1,
            "mad": float(value),
        }
        for index, value in enumerate(per_frame_mad)
    ]
    rollout_mad = float(diff.mean())
    return {
        "comparison_frame_count": int(frame_count),
        "conditioning_length": int(conditioning_length),
        "prediction_horizon": int(requested_horizon),
        "mean_absolute_difference_per_frame": [float(value) for value in per_frame_mad],
        "mean_absolute_difference_by_step": per_step,
        "global_mean_absolute_difference": rollout_mad,
        "aggregate_rollout_mad": rollout_mad,
        "rollout_mean_absolute_difference": rollout_mad,
    }
