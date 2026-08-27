"""Common rollout protocol definitions for predictive-display benchmarks."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Protocol, Sequence


DEFAULT_CONDITIONING_LENGTH = 9
DEFAULT_PREDICTION_HORIZON = 8


@dataclass(frozen=True)
class RolloutProtocolConfig:
    """Frame-index contract shared by all benchmarked model families."""

    conditioning_length: int = DEFAULT_CONDITIONING_LENGTH
    prediction_horizon: int = DEFAULT_PREDICTION_HORIZON

    def __post_init__(self) -> None:
        if self.conditioning_length <= 0:
            raise ValueError("conditioning_length must be positive.")
        if self.prediction_horizon <= 0:
            raise ValueError("prediction_horizon must be positive.")

    @property
    def total_frames(self) -> int:
        """Total clip length represented by the conditioning plus rollout."""
        return self.conditioning_length + self.prediction_horizon


@dataclass(frozen=True)
class RolloutPredictionRequest:
    """Inputs needed by a model wrapper to produce a future rollout."""

    pipeline_config: str | Path
    prompt: str
    conditioning_media_paths: Sequence[str | Path]
    conditioning_start_frames: Sequence[int]
    height: int
    width: int
    seed: int
    output_path: str | Path
    protocol: RolloutProtocolConfig
    input_media_path: Optional[str | Path] = None
    frame_rate: int = 30


@dataclass(frozen=True)
class RolloutPredictionResult:
    """Model output metadata for a rollout prediction."""

    output_file: Optional[str]
    metadata: dict[str, Any]


class RolloutModelWrapper(Protocol):
    """Common interface for model-family adapters."""

    def predict_rollout(self, request: RolloutPredictionRequest) -> RolloutPredictionResult:
        """Generate a future rollout from conditioning frames."""
        ...


def latency_to_prediction_step(
    latency_sec: float,
    *,
    frame_rate: float,
    protocol: RolloutProtocolConfig = RolloutProtocolConfig(),
) -> int:
    """Map latency to a 1-based rollout step for analysis, not core evaluation."""
    if latency_sec < 0:
        raise ValueError("latency_sec must be non-negative.")
    if frame_rate <= 0:
        raise ValueError("frame_rate must be positive.")

    step = max(1, math.ceil(latency_sec * frame_rate))
    return min(step, protocol.prediction_horizon)
