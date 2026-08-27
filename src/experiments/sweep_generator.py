"""Generate sweep definitions from defaults or YAML experiment matrices."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Any

from src.benchmark.protocol import DEFAULT_CONDITIONING_LENGTH, DEFAULT_PREDICTION_HORIZON
from src.benchmark.utils import read_yaml, resolve_repo_path


DEFAULT_MODELS = [
    "configs/models/ltx/ltx-2b.yaml",
    "configs/models/ltx/ltx-2b-fp8.yaml",
    "configs/models/ltx/ltx-13b.yaml",
]
DEFAULT_RESOLUTIONS = [(160, 256), (320, 512)]
DEFAULT_NUM_FRAMES = [DEFAULT_CONDITIONING_LENGTH + DEFAULT_PREDICTION_HORIZON]
DEFAULT_CONDITIONING_FRAME_COUNTS = [DEFAULT_CONDITIONING_LENGTH]


def _normalize_resolution(item: Any) -> tuple[int, int]:
    """Parse a height/width pair from config."""
    if isinstance(item, dict):
        return int(item["height"]), int(item["width"])
    if isinstance(item, (list, tuple)) and len(item) == 2:
        return int(item[0]), int(item[1])
    raise ValueError(f"Unsupported resolution entry: {item!r}")


@dataclass(frozen=True)
class ExperimentMatrixConfig:
    """Normalized experiment matrix configuration."""

    global_config: dict[str, Any]
    experiments: list[dict[str, Any]]


def generate_default_sweep() -> list[dict[str, Any]]:
    """Create the default experiment sweep."""
    experiments: list[dict[str, Any]] = []
    for model_config, (height, width), num_frames, cond_frames in product(
        DEFAULT_MODELS,
        DEFAULT_RESOLUTIONS,
        DEFAULT_NUM_FRAMES,
        DEFAULT_CONDITIONING_FRAME_COUNTS,
    ):
        experiments.append(
            {
                "model": model_config,
                "height": height,
                "width": width,
                "num_frames": num_frames,
                "conditioning_frame_count": cond_frames,
                "conditioning_length": cond_frames,
                "prediction_horizon": num_frames - cond_frames,
            }
        )
    return experiments


def load_experiment_matrix_config(config_path: str | Path) -> ExperimentMatrixConfig:
    """Load an experiment matrix YAML and normalize supported formats."""
    path = resolve_repo_path(config_path) or Path(config_path)
    config = read_yaml(path) or {}

    if isinstance(config, list):
        return ExperimentMatrixConfig(global_config={}, experiments=list(config))

    global_config = dict(config.get("global", {}))

    matrix = config.get("matrix")
    if matrix:
        models = matrix.get("models", DEFAULT_MODELS)
        resolutions = [_normalize_resolution(item) for item in matrix.get("resolutions", DEFAULT_RESOLUTIONS)]
        num_frames_list = matrix.get("num_frames", DEFAULT_NUM_FRAMES)
        conditioning_frame_counts = matrix.get(
            "conditioning_frame_counts", DEFAULT_CONDITIONING_FRAME_COUNTS
        )
        prompt = config.get("prompt", global_config.get("prompt", ""))
        seed = config.get("seed", global_config.get("seed", 171198))
        gt_video = config.get("gt_video", global_config.get("gt_video"))
        compare = config.get("compare", global_config.get("compare", False))
        compare_with_difference = config.get(
            "compare_with_difference",
            global_config.get("compare_with_difference", False),
        )
        conditioning_media_paths = config.get(
            "conditioning_media_paths",
            global_config.get("conditioning_media_paths", []),
        )
        input_media_path = config.get("input_media_path", global_config.get("input_media_path"))

        experiments: list[dict[str, Any]] = []
        for model_config, (height, width), num_frames, cond_frames in product(
            models,
            resolutions,
            num_frames_list,
            conditioning_frame_counts,
        ):
            experiments.append(
                {
                    "model": model_config,
                    "height": height,
                    "width": width,
                    "num_frames": num_frames,
                    "conditioning_frame_count": cond_frames,
                    "conditioning_length": cond_frames,
                    "prediction_horizon": num_frames - cond_frames,
                    "conditioning_media_paths": conditioning_media_paths,
                    "prompt": prompt,
                    "seed": seed,
                    "gt_video": gt_video,
                    "compare": compare,
                    "compare_with_difference": compare_with_difference,
                    "input_media_path": input_media_path,
                }
            )
        return ExperimentMatrixConfig(global_config=global_config, experiments=experiments)

    experiments = config.get("experiments")
    if not experiments:
        return ExperimentMatrixConfig(global_config=global_config, experiments=generate_default_sweep())
    return ExperimentMatrixConfig(global_config=global_config, experiments=list(experiments))


def load_experiment_matrix(config_path: str | Path) -> list[dict[str, Any]]:
    """Backward-compatible helper that returns only experiment rows."""
    return load_experiment_matrix_config(config_path).experiments
