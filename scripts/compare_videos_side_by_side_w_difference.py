#!/usr/bin/env python3
"""Create strict GT vs generated comparisons with a difference heatmap."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


def read_props(cap: cv2.VideoCapture) -> dict[str, float | int]:
    """Read basic video properties from an opened capture."""
    return {
        "fps": cap.get(cv2.CAP_PROP_FPS) or 30.0,
        "w": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "h": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "n": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
    }


def put_header(image: np.ndarray, text: str) -> np.ndarray:
    """Render a simple top banner onto a frame."""
    height, width = image.shape[:2]
    bar_height = max(28, height // 20)
    overlay = image.copy()
    cv2.rectangle(overlay, (0, 0), (width, bar_height), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, image, 0.5, 0, image)
    cv2.putText(
        image,
        text,
        (12, bar_height - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return image


def safe_resize(frame: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Resize a frame to an exact size."""
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)


def validate_matching_sizes(
    gt_size: tuple[int, int],
    gen_size: tuple[int, int],
    *,
    allow_resize: bool,
    gt_path: Path,
    gen_path: Path,
) -> tuple[int, int]:
    """Validate or negotiate a common frame size."""
    if gt_size == gen_size:
        return gt_size
    if not allow_resize:
        raise ValueError(
            "Frame size mismatch between ground truth and generated video. "
            f"GT {gt_path} is {gt_size[0]}x{gt_size[1]} while GEN {gen_path} is "
            f"{gen_size[0]}x{gen_size[1]}. Rebuild clips at the matching resolution "
            "or pass --allow-resize to override explicitly."
        )
    return gt_size


def sample_indices(total: int, count: int, mode: str = "even") -> list[int]:
    """Return frame indices to visualize in the grid."""
    if count <= 0 or count >= total:
        return list(range(total))
    if mode == "even":
        return list(sorted({int(round(index * (total - 1) / (count - 1))) for index in range(count)}))
    return list(range(count))


def extract_frames(
    path: Path,
    *,
    target_size: Optional[tuple[int, int]],
    start_frame: int = 0,
    max_frames: int = 0,
) -> list[np.ndarray]:
    """Load frames from a video, optionally resizing them."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open: {path}")
    if start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    frames: list[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if target_size is not None and (frame.shape[1], frame.shape[0]) != target_size:
            frame = safe_resize(frame, target_size)
        frames.append(frame)
        if max_frames > 0 and len(frames) >= max_frames:
            break
    cap.release()
    return frames


def normalize_frame(frame: np.ndarray) -> np.ndarray:
    """Return a uint8 3-channel BGR frame suitable for PNG writing."""
    if frame.dtype != np.uint8:
        frame = np.clip(frame, 0, 255).astype(np.uint8)
    if frame.ndim == 2:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    if frame.shape[2] == 4:
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    return frame


def add_grid_label(frame: np.ndarray, label: str) -> np.ndarray:
    """Add a compact label banner to a grid tile."""
    tile = normalize_frame(frame).copy()
    height, width = tile.shape[:2]
    bar_height = max(24, height // 8)
    cv2.rectangle(tile, (0, 0), (width, bar_height), (0, 0, 0), -1)
    cv2.putText(
        tile,
        label,
        (8, max(16, bar_height - 7)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return tile


def write_png(path: Path, image: np.ndarray) -> None:
    """Write a PNG and raise a useful error if OpenCV fails."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"Failed to write PNG grid: {path}")


def save_grid_png_table(
    gt_frames: list[np.ndarray],
    gen_frames: list[np.ndarray],
    out_png: Path,
    *,
    fps: float,
    max_cols: int = 10,
    sample_mode: str = "even",
    dpi: int = 200,
) -> None:
    """Save a GT/generated/difference grid PNG."""
    _ = dpi  # Kept for CLI compatibility; OpenCV PNG writing does not use DPI.
    frame_count = min(len(gt_frames), len(gen_frames))
    if frame_count == 0:
        raise ValueError("No frames to visualize.")

    indices = sample_indices(frame_count, min(max_cols, frame_count), mode=sample_mode)
    gt_tiles: list[np.ndarray] = []
    gen_tiles: list[np.ndarray] = []
    diff_tiles: list[np.ndarray] = []
    for index in indices:
        diff = cv2.absdiff(gt_frames[index], gen_frames[index])
        ms = int((index / fps) * 1000)
        diff_gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
        diff_heatmap = cv2.applyColorMap(diff_gray, cv2.COLORMAP_JET)
        gt_tiles.append(add_grid_label(gt_frames[index], f"GT t={ms}ms"))
        gen_tiles.append(add_grid_label(gen_frames[index], f"GEN t={ms}ms"))
        diff_tiles.append(add_grid_label(diff_heatmap, f"DIFF t={ms}ms"))

    grid = cv2.vconcat([
        cv2.hconcat(gt_tiles),
        cv2.hconcat(gen_tiles),
        cv2.hconcat(diff_tiles),
    ])
    write_png(out_png, grid)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser."""
    parser = argparse.ArgumentParser(description="Create a strict GT/generated/difference comparison.")
    parser.add_argument("--gt", required=True, help="Path to ground-truth FUTURE video (no conditioning).")
    parser.add_argument("--gen", required=True, help="Path to generated video (includes conditioning + future).")
    parser.add_argument("--cond-frames", type=int, required=True, help="Number of conditioning frames at the start of the generated video.")
    parser.add_argument("--out", default="", help="Optional path to save comparison MP4.")
    parser.add_argument("--display", type=int, default=0, help="1 to show a preview window.")
    parser.add_argument("--max-frames", type=int, default=0, help="Stop comparison after this many aligned frames (0 = no limit).")
    parser.add_argument("--label-gt", dest="label_gt", default="Ground Truth", help="Left label text.")
    parser.add_argument("--label-gen", dest="label_gen", default="Generated", help="Middle label text.")
    parser.add_argument("--grid-out", default="", help="If set, write a PNG grid with a difference row.")
    parser.add_argument("--grid-frames", type=int, default=10, help="Number of columns/frames in the grid PNG.")
    parser.add_argument("--grid-sample", choices=["first", "even"], default="even", help="How to choose frames for the grid.")
    parser.add_argument("--grid-dpi", type=int, default=200, help="DPI for the grid PNG.")
    parser.add_argument("--allow-resize", action="store_true", help="Explicitly allow resizing when GT and generated sizes differ.")
    return parser


def main() -> None:
    """CLI entry point."""
    args = build_parser().parse_args()
    gt_path = Path(args.gt)
    gen_path = Path(args.gen)
    if not gt_path.exists():
        raise FileNotFoundError(f"GT not found: {gt_path}")
    if not gen_path.exists():
        raise FileNotFoundError(f"GEN not found: {gen_path}")

    cap_gt = cv2.VideoCapture(str(gt_path))
    cap_gen = cv2.VideoCapture(str(gen_path))
    if not cap_gt.isOpened():
        raise RuntimeError(f"Failed to open: {gt_path}")
    if not cap_gen.isOpened():
        raise RuntimeError(f"Failed to open: {gen_path}")

    props_gt = read_props(cap_gt)
    props_gen = read_props(cap_gen)
    if args.cond_frames >= props_gen["n"]:
        raise ValueError(f"--cond-frames ({args.cond_frames}) >= gen total frames ({props_gen['n']}).")

    target_size = validate_matching_sizes(
        (int(props_gt["w"]), int(props_gt["h"])),
        (int(props_gen["w"]), int(props_gen["h"])),
        allow_resize=bool(args.allow_resize),
        gt_path=gt_path,
        gen_path=gen_path,
    )
    out_fps = props_gt["fps"] if props_gt["fps"] > 0 else (props_gen["fps"] or 30.0)
    cap_gen.set(cv2.CAP_PROP_POS_FRAMES, args.cond_frames)

    total_aligned = min(int(props_gt["n"]), int(props_gen["n"]) - args.cond_frames)
    if args.max_frames > 0:
        total_aligned = min(total_aligned, args.max_frames)

    writer = None
    if args.out:
        out_path = Path(args.out)
        writer = cv2.VideoWriter(
            str(out_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            out_fps,
            (target_size[0] * 3, target_size[1]),
        )
        if not writer.isOpened():
            raise RuntimeError(f"Failed to open VideoWriter: {out_path}")

    gt_frames_for_grid: list[np.ndarray] = []
    gen_frames_for_grid: list[np.ndarray] = []
    processed = 0
    while processed < total_aligned:
        ok_gt, frame_gt = cap_gt.read()
        ok_gen, frame_gen = cap_gen.read()
        if not ok_gt or not ok_gen:
            break

        if (frame_gt.shape[1], frame_gt.shape[0]) != target_size:
            frame_gt = safe_resize(frame_gt, target_size)
        if (frame_gen.shape[1], frame_gen.shape[0]) != target_size:
            frame_gen = safe_resize(frame_gen, target_size)

        ms = int((processed / out_fps) * 1000)
        left = put_header(frame_gt.copy(), f"{args.label_gt}  |  t={ms} ms")
        middle = put_header(frame_gen.copy(), f"{args.label_gen} |  t={ms} ms")
        diff = cv2.absdiff(frame_gt, frame_gen)
        diff_gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
        right = put_header(cv2.applyColorMap(diff_gray, cv2.COLORMAP_JET), f"Diff Heatmap |  t={ms} ms")
        combo = cv2.hconcat([left, middle, right])

        if args.display:
            cv2.imshow("GT vs Generated vs Difference", combo)
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break
        if writer is not None:
            writer.write(combo)
        if args.grid_out:
            gt_frames_for_grid.append(frame_gt.copy())
            gen_frames_for_grid.append(frame_gen.copy())
        processed += 1

    cap_gt.release()
    cap_gen.release()
    if writer is not None:
        writer.release()
    if args.display:
        cv2.destroyAllWindows()

    print(f"Aligned frames available: {total_aligned}")
    print(f"Frames processed: {processed}")
    if args.out:
        print(f"Saved comparison video to: {args.out}")

    if args.grid_out:
        if not gt_frames_for_grid or not gen_frames_for_grid:
            gt_frames_for_grid = extract_frames(gt_path, target_size=target_size, start_frame=0, max_frames=total_aligned)
            gen_frames_for_grid = extract_frames(gen_path, target_size=target_size, start_frame=args.cond_frames, max_frames=total_aligned)
        save_grid_png_table(
            gt_frames_for_grid,
            gen_frames_for_grid,
            Path(args.grid_out),
            fps=float(out_fps),
            max_cols=args.grid_frames,
            sample_mode=args.grid_sample,
            dpi=args.grid_dpi,
        )
        print(f"Saved comparison grid to: {args.grid_out}")


if __name__ == "__main__":
    main()
