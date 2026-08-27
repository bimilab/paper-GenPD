"""Build reproducible, resolution-aware clip-bank assets and manifests."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import cv2

from src.benchmark.utils import ensure_dir, read_yaml, repo_root, resolve_repo_path, setup_logger


CLIP_BANK_DIR = Path("clip_bank")
MANIFESTS_DIR = Path("manifests") / "clips"
CLIP_MANIFEST_CSV = MANIFESTS_DIR / "clip_manifest.csv"
CLIP_MANIFEST_JSON = MANIFESTS_DIR / "clip_manifest.json"
DEFAULT_FRAME_WIDTH = 9


@dataclass(frozen=True)
class ResolutionSpec:
    """Target clip-bank resolution."""

    width: int
    height: int

    @property
    def label(self) -> str:
        return f"{self.width}x{self.height}"


@dataclass(frozen=True)
class ClipSequenceConfig:
    """Expanded input configuration for one resolution-aware clip variant."""

    town: str
    source_image_dir: str
    sequence_start: int
    cond_frames: int
    gt_frames: int
    fps: int
    resize_width: int
    resize_height: int
    notes: str = ""

    @property
    def cond_start(self) -> int:
        return self.sequence_start

    @property
    def cond_end(self) -> int:
        return self.sequence_start + self.cond_frames - 1

    @property
    def gt_start(self) -> int:
        return self.cond_end + 1

    @property
    def gt_end(self) -> int:
        return self.gt_start + self.gt_frames - 1

    @property
    def sequence_end(self) -> int:
        return self.gt_end

    @property
    def clip_resolution(self) -> str:
        return f"{self.resize_width}x{self.resize_height}"

    @property
    def clip_id(self) -> str:
        return (
            f"clip_{self.town}_{self.sequence_start}_{self.sequence_end}"
            f"_fps{self.fps}_cond{self.cond_frames}_gt{self.gt_frames}"
            f"_res{self.clip_resolution}"
        )


def zero_name(index: int, width: int = DEFAULT_FRAME_WIDTH) -> str:
    """Return zero-padded frame index text used by CARLA image dumps."""
    return str(index).zfill(width)


def load_images_as_list(data_dir: Path, indices: list[int]) -> tuple[list[Any], list[Path]]:
    """Load sequential PNG frames from a directory."""
    frames: list[Any] = []
    paths: list[Path] = []
    for index in indices:
        image_path = data_dir / f"image_{zero_name(index)}.png"
        if not image_path.exists():
            raise FileNotFoundError(f"Missing frame: {image_path}")
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Failed to read image: {image_path}")
        frames.append(image)
        paths.append(image_path)
    return frames, paths


def resize_frame(image: Any, target_size: tuple[int, int] | None = None) -> Any:
    """Resize an image to an exact target size when requested."""
    if target_size is None:
        return image
    target_width, target_height = target_size
    if target_width <= 0 or target_height <= 0:
        return image
    if image.shape[1] == target_width and image.shape[0] == target_height:
        return image
    return cv2.resize(image, (target_width, target_height), interpolation=cv2.INTER_AREA)


def write_video(
    frames: list[Any],
    out_path: Path,
    fps: int,
    target_size: tuple[int, int] | None = None,
) -> None:
    """Write a list of frames to an MP4 file."""
    if not frames:
        raise ValueError("No frames to write.")

    resized_frames = [resize_frame(frame, target_size) for frame in frames]
    height, frame_width = resized_frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (frame_width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter: {out_path}")

    for frame in resized_frames:
        if frame.shape[:2] != (height, frame_width):
            frame = cv2.resize(frame, (frame_width, height), interpolation=cv2.INTER_AREA)
        writer.write(frame)

    writer.release()


def write_frame_list(paths: list[Path], out_txt: Path) -> None:
    """Write a reproducible frame manifest text file."""
    out_txt.write_text("\n".join(str(path) for path in paths) + "\n", encoding="utf-8")


def _relative_to_repo(path: Path) -> str:
    """Return a path relative to the repository root when possible."""
    try:
        return str(path.resolve().relative_to(repo_root()))
    except ValueError:
        return str(path.resolve())


def _write_clip_meta(path: Path, metadata: dict[str, Any]) -> None:
    """Write a single clip metadata JSON file."""
    path.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")


def _normalize_resolution(item: Any) -> ResolutionSpec:
    """Parse a resolution entry from YAML."""
    if isinstance(item, dict):
        return ResolutionSpec(width=int(item["width"]), height=int(item["height"]))
    if isinstance(item, (list, tuple)) and len(item) == 2:
        return ResolutionSpec(width=int(item[0]), height=int(item[1]))
    raise ValueError(f"Unsupported target resolution: {item!r}")


def load_clip_sequences(config_path: str | Path) -> list[ClipSequenceConfig]:
    """Load clip sequence definitions from YAML and expand across target resolutions."""
    resolved_path = resolve_repo_path(config_path) or Path(config_path)
    config = read_yaml(resolved_path) or {}
    items = config.get("clips") or config.get("sequences") or []
    if not items:
        raise ValueError(f"No clip definitions found in {resolved_path}")

    target_resolutions = [_normalize_resolution(item) for item in config.get("target_resolutions", [])]
    if not target_resolutions:
        raise ValueError("clip_sources.yaml must define at least one target resolution.")

    default_fps = int(config.get("default_fps", 15))
    sequences: list[ClipSequenceConfig] = []
    for raw_item in items:
        sequence_start = int(raw_item["sequence_start"])
        cond_frames = int(raw_item["cond_frames"])
        gt_frames = int(raw_item["gt_frames"])
        sequence_end = raw_item.get("sequence_end")
        expected_end = sequence_start + cond_frames + gt_frames - 1
        if sequence_end is not None and int(sequence_end) != expected_end:
            raise ValueError(
                f"Sequence {raw_item.get('town', '<unknown>')} start={sequence_start} "
                f"declared sequence_end={sequence_end} but expected {expected_end}."
            )

        for resolution in target_resolutions:
            sequences.append(
                ClipSequenceConfig(
                    town=str(raw_item["town"]),
                    source_image_dir=str(raw_item["source_image_dir"]),
                    sequence_start=sequence_start,
                    cond_frames=cond_frames,
                    gt_frames=gt_frames,
                    fps=int(raw_item.get("fps", default_fps)),
                    resize_width=resolution.width,
                    resize_height=resolution.height,
                    notes=str(raw_item.get("notes", "")),
                )
            )

    return sequences


def _build_clip_metadata(sequence: ClipSequenceConfig) -> dict[str, Any]:
    """Build the per-clip metadata payload."""
    return {
        "clip_id": sequence.clip_id,
        "town": sequence.town,
        "source_image_dir": _relative_to_repo(resolve_repo_path(sequence.source_image_dir) or Path(sequence.source_image_dir)),
        "fps": sequence.fps,
        "sequence_start": sequence.sequence_start,
        "sequence_end": sequence.sequence_end,
        "resize_width": sequence.resize_width,
        "resize_height": sequence.resize_height,
        "clip_resolution": sequence.clip_resolution,
        "conditioning": {
            "start": sequence.cond_start,
            "end": sequence.cond_end,
            "num_frames": sequence.cond_frames,
            "video_path": "conditioning.mp4",
            "frames_txt": "conditioning_frames.txt",
        },
        "ground_truth": {
            "start": sequence.gt_start,
            "end": sequence.gt_end,
            "num_frames": sequence.gt_frames,
            "video_path": "ground_truth.mp4",
            "frames_txt": "ground_truth_frames.txt",
        },
        "notes": sequence.notes,
    }


def _manifest_row_from_metadata(metadata: dict[str, Any], clip_dir: Path) -> dict[str, Any]:
    """Convert per-clip metadata into the flat CSV manifest schema."""
    conditioning = metadata["conditioning"]
    ground_truth = metadata["ground_truth"]
    return {
        "clip_id": metadata["clip_id"],
        "town": metadata["town"],
        "source_image_dir": metadata["source_image_dir"],
        "fps": metadata["fps"],
        "sequence_start": metadata["sequence_start"],
        "sequence_end": metadata["sequence_end"],
        "resize_width": metadata["resize_width"],
        "resize_height": metadata["resize_height"],
        "clip_resolution": metadata["clip_resolution"],
        "cond_start": conditioning["start"],
        "cond_end": conditioning["end"],
        "cond_num_frames": conditioning["num_frames"],
        "gt_start": ground_truth["start"],
        "gt_end": ground_truth["end"],
        "gt_num_frames": ground_truth["num_frames"],
        "conditioning_video": _relative_to_repo(clip_dir / conditioning["video_path"]),
        "ground_truth_video": _relative_to_repo(clip_dir / ground_truth["video_path"]),
        "conditioning_frames_txt": _relative_to_repo(clip_dir / conditioning["frames_txt"]),
        "ground_truth_frames_txt": _relative_to_repo(clip_dir / ground_truth["frames_txt"]),
        "meta_json": _relative_to_repo(clip_dir / "meta.json"),
    }


def build_clip_bank(
    config_path: str | Path,
    *,
    clip_bank_root: str | Path = CLIP_BANK_DIR,
    manifests_root: str | Path = MANIFESTS_DIR,
    logger_name: str = "data.clip_bank_builder",
) -> dict[str, Any]:
    """Build clip assets and emit resolution-aware clip-bank manifests."""
    sequences = load_clip_sequences(config_path)
    clip_bank_root_path = ensure_dir(resolve_repo_path(clip_bank_root) or Path(clip_bank_root))
    manifests_root_path = ensure_dir(resolve_repo_path(manifests_root) or Path(manifests_root))
    logger = setup_logger(logger_name)

    clip_manifest_json: list[dict[str, Any]] = []
    clip_manifest_rows: list[dict[str, Any]] = []

    logger.info("Building clip bank from %s with %d variants", config_path, len(sequences))
    for sequence in sequences:
        source_image_dir = resolve_repo_path(sequence.source_image_dir) or Path(sequence.source_image_dir)
        clip_dir = ensure_dir(
            clip_bank_root_path / sequence.clip_resolution / sequence.town / sequence.clip_id
        )

        cond_indices = list(range(sequence.cond_start, sequence.cond_end + 1))
        gt_indices = list(range(sequence.gt_start, sequence.gt_end + 1))
        logger.info(
            "Creating %s from %s at %s",
            sequence.clip_id,
            source_image_dir,
            sequence.clip_resolution,
        )

        conditioning_frames, conditioning_paths = load_images_as_list(source_image_dir, cond_indices)
        ground_truth_frames, ground_truth_paths = load_images_as_list(source_image_dir, gt_indices)

        conditioning_video = clip_dir / "conditioning.mp4"
        ground_truth_video = clip_dir / "ground_truth.mp4"
        conditioning_frames_txt = clip_dir / "conditioning_frames.txt"
        ground_truth_frames_txt = clip_dir / "ground_truth_frames.txt"
        meta_json = clip_dir / "meta.json"
        target_size = (sequence.resize_width, sequence.resize_height)

        write_video(conditioning_frames, conditioning_video, sequence.fps, target_size=target_size)
        write_video(ground_truth_frames, ground_truth_video, sequence.fps, target_size=target_size)
        write_frame_list(conditioning_paths, conditioning_frames_txt)
        write_frame_list(ground_truth_paths, ground_truth_frames_txt)

        metadata = _build_clip_metadata(sequence)
        _write_clip_meta(meta_json, metadata)
        clip_manifest_json.append(metadata)
        clip_manifest_rows.append(_manifest_row_from_metadata(metadata, clip_dir))

    csv_path = manifests_root_path / CLIP_MANIFEST_CSV.name
    json_path = manifests_root_path / CLIP_MANIFEST_JSON.name
    _write_clip_manifest_csv(csv_path, clip_manifest_rows)
    json_path.write_text(json.dumps(clip_manifest_json, indent=2, sort_keys=True), encoding="utf-8")
    logger.info("Wrote clip manifest CSV to %s", csv_path)
    logger.info("Wrote clip manifest JSON to %s", json_path)
    return {
        "total_clips": len(clip_manifest_rows),
        "clip_manifest_csv": _relative_to_repo(csv_path),
        "clip_manifest_json": _relative_to_repo(json_path),
        "clip_bank_root": _relative_to_repo(clip_bank_root_path),
    }


def _write_clip_manifest_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write the flat clip manifest CSV."""
    fieldnames = [
        "clip_id",
        "town",
        "source_image_dir",
        "fps",
        "sequence_start",
        "sequence_end",
        "resize_width",
        "resize_height",
        "clip_resolution",
        "cond_start",
        "cond_end",
        "cond_num_frames",
        "gt_start",
        "gt_end",
        "gt_num_frames",
        "conditioning_video",
        "ground_truth_video",
        "conditioning_frames_txt",
        "ground_truth_frames_txt",
        "meta_json",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for the clip-bank builder."""
    parser = argparse.ArgumentParser(description="Create resolution-aware clip-bank assets and manifests.")
    parser.add_argument("--config", default="manifests/clips/clip_sources.yaml", help="Clip source YAML config.")
    parser.add_argument("--clip-bank-root", default=str(CLIP_BANK_DIR), help="Root directory for clip assets.")
    parser.add_argument("--manifests-root", default=str(MANIFESTS_DIR), help="Directory for generated manifests.")
    return parser


def main(argv: Optional[list[str]] = None) -> None:
    """CLI entry point for clip-bank generation."""
    args = build_parser().parse_args(argv)
    summary = build_clip_bank(
        args.config,
        clip_bank_root=args.clip_bank_root,
        manifests_root=args.manifests_root,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
