"""Expand resolution-aware clip manifests into reproducible experiment matrices."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Any, Optional

import yaml

from src.benchmark.protocol import DEFAULT_CONDITIONING_LENGTH, DEFAULT_PREDICTION_HORIZON
from src.benchmark.utils import ensure_dir, read_yaml, repo_root, resolve_repo_path, setup_logger


MANIFESTS_DIR = Path("manifests")
CLIP_MANIFEST_CSV = MANIFESTS_DIR / "clips" / "clip_manifest.csv"
GENERATED_MANIFESTS_DIR = MANIFESTS_DIR / "generated"
DEFAULT_EXPERIMENT_MATRIX_STEM = "experiment_matrix"


@dataclass(frozen=True)
class ClipManifestRecord:
    """Flat clip-manifest row used to seed experiments."""

    clip_id: str
    town: str
    source_image_dir: str
    fps: int
    sequence_start: int
    sequence_end: int
    resize_width: int
    resize_height: int
    clip_resolution: str
    cond_start: int
    cond_end: int
    cond_num_frames: int
    gt_start: int
    gt_end: int
    gt_num_frames: int
    conditioning_video: str
    ground_truth_video: str
    conditioning_frames_txt: str
    ground_truth_frames_txt: str
    meta_json: str


def _as_list(value: Any) -> list[Any]:
    """Normalize scalars to a single-item list."""
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def _as_bool_list(value: Any, default: bool) -> list[bool]:
    """Normalize boolean config entries."""
    if value is None:
        return [default]
    normalized: list[bool] = []
    for item in _as_list(value):
        if isinstance(item, bool):
            normalized.append(item)
        elif isinstance(item, str):
            lowered = item.strip().lower()
            if lowered in {"true", "1", "yes", "on"}:
                normalized.append(True)
            elif lowered in {"false", "0", "no", "off"}:
                normalized.append(False)
            else:
                raise ValueError(f"Unsupported boolean value: {item!r}")
        else:
            normalized.append(bool(item))
    return normalized


def _relative_to_repo(path: Path) -> str:
    """Return a path relative to the repo root when possible."""
    try:
        return str(path.resolve().relative_to(repo_root()))
    except ValueError:
        return str(path.resolve())


def load_clip_manifest_rows(manifest_path: str | Path) -> list[ClipManifestRecord]:
    """Load the generated clip manifest CSV."""
    resolved_path = resolve_repo_path(manifest_path) or Path(manifest_path)
    with resolved_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return [
            ClipManifestRecord(
                clip_id=row["clip_id"],
                town=row["town"],
                source_image_dir=row["source_image_dir"],
                fps=int(row["fps"]),
                sequence_start=int(row["sequence_start"]),
                sequence_end=int(row["sequence_end"]),
                resize_width=int(row["resize_width"]),
                resize_height=int(row["resize_height"]),
                clip_resolution=row["clip_resolution"],
                cond_start=int(row["cond_start"]),
                cond_end=int(row["cond_end"]),
                cond_num_frames=int(row["cond_num_frames"]),
                gt_start=int(row["gt_start"]),
                gt_end=int(row["gt_end"]),
                gt_num_frames=int(row["gt_num_frames"]),
                conditioning_video=row["conditioning_video"],
                ground_truth_video=row["ground_truth_video"],
                conditioning_frames_txt=row["conditioning_frames_txt"],
                ground_truth_frames_txt=row["ground_truth_frames_txt"],
                meta_json=row["meta_json"],
            )
            for row in reader
        ]


def _normalize_resolution(item: Any) -> tuple[int, int]:
    """Parse a height/width pair from YAML."""
    if isinstance(item, dict):
        return int(item["height"]), int(item["width"])
    if isinstance(item, (list, tuple)) and len(item) == 2:
        return int(item[0]), int(item[1])
    raise ValueError(f"Unsupported resolution entry: {item!r}")


def _filtered_clips(records: list[ClipManifestRecord], filters: dict[str, Any]) -> list[ClipManifestRecord]:
    """Filter clips using optional ids or town selectors."""
    clip_ids = set(_as_list(filters.get("clip_ids")))
    towns = set(_as_list(filters.get("towns")))

    filtered = records
    if clip_ids:
        filtered = [record for record in filtered if record.clip_id in clip_ids]
    if towns:
        filtered = [record for record in filtered if record.town in towns]
    return filtered


def _clips_by_resolution(records: list[ClipManifestRecord]) -> dict[str, list[ClipManifestRecord]]:
    """Group clip records by their explicit resolution."""
    grouped: dict[str, list[ClipManifestRecord]] = {}
    for record in records:
        grouped.setdefault(record.clip_resolution, []).append(record)
    return grouped


def build_experiment_matrix(
    config_path: str | Path,
    *,
    clip_manifest_path: str | Path = CLIP_MANIFEST_CSV,
    manifests_root: str | Path = MANIFESTS_DIR,
    logger_name: str = "data.experiment_matrix_builder",
) -> dict[str, Any]:
    """Build experiment-matrix YAML and CSV from the clip manifest."""
    resolved_config = resolve_repo_path(config_path) or Path(config_path)
    config = read_yaml(resolved_config) or {}
    manifest_records = load_clip_manifest_rows(clip_manifest_path)
    filters = config.get("filters", {})
    selected_records = _filtered_clips(manifest_records, filters)
    if not selected_records:
        raise ValueError("No clips matched the experiment-matrix filters.")

    manifests_root_path = ensure_dir(resolve_repo_path(manifests_root) or Path(manifests_root))
    logger = setup_logger(logger_name)

    global_config = {
        "output_root": str(config.get("global", {}).get("output_root", "results")),
        "compare": bool(config.get("global", {}).get("compare", True)),
        "compare_with_difference": bool(config.get("global", {}).get("compare_with_difference", True)),
        "prompt": str(config.get("global", {}).get("prompt", "driving forward on a road")),
        "seed": int(config.get("global", {}).get("seed", 171198)),
        "conditioning_length": int(
            config.get("global", {}).get("conditioning_length", DEFAULT_CONDITIONING_LENGTH)
        ),
        "prediction_horizon": int(
            config.get("global", {}).get("prediction_horizon", DEFAULT_PREDICTION_HORIZON)
        ),
    }
    matrix = config.get("matrix", {})
    models = [str(model) for model in _as_list(matrix.get("models"))]
    if not models:
        raise ValueError("matrix.models must contain at least one model config path.")
    resolutions = [_normalize_resolution(item) for item in _as_list(matrix.get("resolutions"))]
    if not resolutions:
        raise ValueError("matrix.resolutions must contain at least one height/width pair.")
    num_frames_values = [int(value) for value in _as_list(matrix.get("num_frames"))]
    if not num_frames_values:
        raise ValueError("matrix.num_frames must contain at least one value.")
    prompts = [str(value) for value in _as_list(matrix.get("prompt", global_config["prompt"]))]
    compare_values = _as_bool_list(matrix.get("compare"), global_config["compare"])
    compare_with_difference_values = _as_bool_list(
        matrix.get("compare_with_difference"),
        global_config["compare_with_difference"],
    )

    grouped_records = _clips_by_resolution(selected_records)
    experiments: list[dict[str, Any]] = []
    experiment_rows: list[dict[str, Any]] = []
    experiment_index = 1

    logger.info("Building experiment matrix from %d resolution-aware clips", len(selected_records))
    for height, width in resolutions:
        clip_resolution = f"{width}x{height}"
        matching_records = grouped_records.get(clip_resolution, [])
        if not matching_records:
            logger.warning("No clip-bank entries found for resolution %s", clip_resolution)
            continue

        for record, model, num_frames, prompt, compare, compare_with_difference in product(
            matching_records,
            models,
            num_frames_values,
            prompts,
            compare_values,
            compare_with_difference_values,
        ):
            if num_frames != record.cond_num_frames + record.gt_num_frames:
                raise ValueError(
                    "matrix.num_frames must equal cond_frames + gt_frames for rollout evaluation. "
                    f"clip_id={record.clip_id}, num_frames={num_frames}, "
                    f"cond_frames={record.cond_num_frames}, gt_frames={record.gt_num_frames}."
                )
            experiment = {
                "experiment_id": f"exp_{experiment_index:04d}",
                "clip_id": record.clip_id,
                "clip_resolution": record.clip_resolution,
                "conditioning_video": record.conditioning_video,
                "ground_truth_video": record.ground_truth_video,
                "cond_frames": record.cond_num_frames,
                "gt_frames": record.gt_num_frames,
                "conditioning_length": record.cond_num_frames,
                "prediction_horizon": record.gt_num_frames,
                "model": model,
                "height": height,
                "width": width,
                "num_frames": num_frames,
                "cond_start": 0,
                "prompt": prompt,
                "compare": bool(compare or compare_with_difference),
                "compare_with_difference": bool(compare_with_difference),
                "seed": global_config["seed"],
            }
            experiments.append(experiment)
            experiment_rows.append(experiment.copy())
            experiment_index += 1

    if not experiments:
        raise ValueError("No experiments were generated. Check matrix resolutions against clip_manifest.csv.")

    output_stem = str(config.get("output_stem", DEFAULT_EXPERIMENT_MATRIX_STEM)).strip()
    if not output_stem:
        raise ValueError("output_stem must not be empty.")
    yaml_path = manifests_root_path / f"{output_stem}.yaml"
    csv_path = manifests_root_path / f"{output_stem}.csv"
    yaml_payload = {"global": global_config, "experiments": experiments}
    yaml_path.write_text(yaml.safe_dump(yaml_payload, sort_keys=False), encoding="utf-8")
    _write_experiment_matrix_csv(csv_path, experiment_rows)
    logger.info("Wrote experiment matrix YAML to %s", yaml_path)
    logger.info("Wrote experiment matrix CSV to %s", csv_path)
    return {
        "total_experiments": len(experiments),
        "experiment_matrix_yaml": _relative_to_repo(yaml_path),
        "experiment_matrix_csv": _relative_to_repo(csv_path),
        "selected_clips": len(selected_records),
    }


def _write_experiment_matrix_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write the experiment matrix as CSV."""
    fieldnames = [
        "experiment_id",
        "clip_id",
        "clip_resolution",
        "conditioning_video",
        "ground_truth_video",
        "cond_frames",
        "gt_frames",
        "conditioning_length",
        "prediction_horizon",
        "model",
        "height",
        "width",
        "num_frames",
        "cond_start",
        "prompt",
        "compare",
        "compare_with_difference",
        "seed",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for experiment-matrix generation."""
    parser = argparse.ArgumentParser(description="Create experiment matrices from clip manifests.")
    parser.add_argument("--config", default="manifests/matrices/base_matrix.yaml", help="Matrix builder YAML config.")
    parser.add_argument("--clip-manifest", default=str(CLIP_MANIFEST_CSV), help="Input clip manifest CSV.")
    parser.add_argument("--manifests-root", default=str(GENERATED_MANIFESTS_DIR), help="Directory for generated manifests.")
    return parser


def main(argv: Optional[list[str]] = None) -> None:
    """CLI entry point for experiment matrix generation."""
    args = build_parser().parse_args(argv)
    summary = build_experiment_matrix(
        args.config,
        clip_manifest_path=args.clip_manifest,
        manifests_root=args.manifests_root,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
