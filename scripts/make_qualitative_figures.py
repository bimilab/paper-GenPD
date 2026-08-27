#!/usr/bin/env python3
"""Build paper-ready qualitative comparison figures from saved run artifacts."""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont


DEFAULT_CLIPS = [
    "clip_Town01_300_316_fps15_cond9_gt8_res512x320",
    "clip_Town01_520_536_fps15_cond9_gt8_res512x320",
]
DEFAULT_MODELS = ["ltx2b", "ltx13b", "svd", "wan_i2v", "wan_vace"]
DIFFERENCE_MODELS = ["ltx13b", "svd", "wan_i2v", "wan_vace"]
MODEL_LABELS = {
    "ltx2b": "LTX 2B",
    "ltx13b": "LTX 13B",
    "svd": "SVD 1.1",
    "wan_i2v": "Wan I2V",
    "wan_vace": "Wan VACE",
}
MODEL_PATTERNS = {
    "ltx2b": {"ltx-2b", "ltxv-2b-0.9.8-distilled"},
    "ltx13b": {"ltx-13b", "ltxv-13b-0.9.8-distilled"},
    "svd": {"svd-1.1"},
    "wan_i2v": {"wan-i2v"},
    "wan_vace": {"wan-vace-1.3b", "wan2.1-vace-1.3b"},
}
COND_FRAMES = 9
PREDICTION_HORIZON = 8


@dataclass(frozen=True)
class SelectedRun:
    """Resolved run artifact for one model and clip."""

    model_key: str
    result_json: Path
    run_dir: Path
    output_video: Path
    timestamp: str
    model_run_key: str


def _font(size: int, *, bold: bool = False) -> ImageFont.ImageFont:
    """Load a readable font with a PIL fallback."""
    filename = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    path = Path("/usr/share/fonts/truetype/dejavu") / filename
    if path.exists():
        return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def _timestamp_for_path(path: Path, results_root: Path) -> str:
    """Return the immediate timestamp folder containing a result path."""
    try:
        relative = path.resolve().relative_to(results_root.resolve())
    except ValueError:
        return ""
    return relative.parts[0] if relative.parts else ""


def _model_stem(result: dict[str, Any]) -> str:
    """Extract a model stem from result metadata."""
    model_run_key = str(result.get("model_run_key") or "")
    if model_run_key:
        return model_run_key.split("_", maxsplit=1)[0]
    model = str(result.get("model") or "")
    return Path(model).stem if model else ""


def _matches_model(result: dict[str, Any], model_key: str) -> bool:
    """Return true when result metadata matches a model key."""
    stem = _model_stem(result)
    return stem in MODEL_PATTERNS.get(model_key, set())


def _resolve_output_video(result: dict[str, Any], result_json: Path) -> Optional[Path]:
    """Resolve generated rollout video path from result metadata."""
    output_video = result.get("output_video")
    if output_video:
        path = Path(str(output_video)).expanduser()
        if path.exists():
            return path
    generated_dir = result_json.parent / "generated"
    candidates = sorted(generated_dir.glob("*__generated.mp4"))
    return candidates[0] if candidates else None


def _selected_from_result_json(result_json: Path, model_key: str, results_root: Path) -> Optional[SelectedRun]:
    """Build a selected-run record from result.json when it is usable."""
    try:
        result = json.loads(result_json.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if result.get("status") != "success":
        return None
    output_video = _resolve_output_video(result, result_json)
    if output_video is None:
        return None
    return SelectedRun(
        model_key=model_key,
        result_json=result_json,
        run_dir=result_json.parent,
        output_video=output_video,
        timestamp=_timestamp_for_path(result_json, results_root),
        model_run_key=str(result.get("model_run_key") or result_json.parent.parent.name),
    )


def _find_latest_run(results_root: Path, clip_id: str, model_key: str) -> Optional[SelectedRun]:
    """Find the most recent successful run for a model/clip pair."""
    candidates: list[SelectedRun] = []
    timestamp_dirs = sorted(
        [path for path in results_root.iterdir() if path.is_dir()],
        key=lambda path: path.name,
        reverse=True,
    )
    for timestamp_dir in timestamp_dirs:
        if not re.match(r"^\d{8}_\d{6}$", timestamp_dir.name):
            continue
        for result_json in sorted(timestamp_dir.rglob("result.json")):
            if result_json.parent.name != clip_id:
                continue
            try:
                result = json.loads(result_json.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if result.get("clip_id") != clip_id or not _matches_model(result, model_key):
                continue
            selected = _selected_from_result_json(result_json, model_key, results_root)
            if selected is not None:
                candidates.append(selected)
        if candidates:
            return candidates[0]
    return None


def _parse_overrides(values: list[str]) -> dict[str, Path]:
    """Parse MODEL=PATH override values."""
    overrides: dict[str, Path] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"Override must use MODEL=PATH format: {value}")
        model_key, path = value.split("=", maxsplit=1)
        model_key = model_key.strip()
        if model_key not in MODEL_LABELS:
            raise ValueError(f"Unknown model override key: {model_key}")
        overrides[model_key] = Path(path).expanduser()
    return overrides


def _resolve_override(path: Path, model_key: str, results_root: Path) -> SelectedRun:
    """Resolve an explicit override path to a selected run."""
    if path.is_dir():
        result_json = path / "result.json"
    else:
        result_json = path
    if not result_json.exists():
        raise FileNotFoundError(f"Override result.json not found for {model_key}: {path}")
    selected = _selected_from_result_json(result_json, model_key, results_root)
    if selected is None:
        raise ValueError(f"Override is not a successful run with a generated video: {path}")
    return selected


def _clip_resolution(clip_id: str) -> str:
    """Extract resolution string from a clip id."""
    match = re.search(r"_res(\d+x\d+)$", clip_id)
    if not match:
        raise ValueError(f"Clip id does not include a _res<width>x<height> suffix: {clip_id}")
    return match.group(1)


def _clip_town(clip_id: str) -> str:
    """Extract town from standard clip id."""
    parts = clip_id.split("_")
    if len(parts) < 2:
        raise ValueError(f"Cannot extract town from clip id: {clip_id}")
    return parts[1]


def _ground_truth_video(clip_id: str, clip_bank_root: Path) -> Path:
    """Resolve GT video from clip-bank layout."""
    path = clip_bank_root / _clip_resolution(clip_id) / _clip_town(clip_id) / clip_id / "ground_truth.mp4"
    if not path.exists():
        raise FileNotFoundError(f"Ground-truth video not found for {clip_id}: {path}")
    return path


def _read_video_frames(path: Path) -> list[np.ndarray]:
    """Read RGB frames from a video."""
    reader = imageio.get_reader(str(path))
    try:
        return [np.asarray(frame)[..., :3].astype(np.uint8) for frame in reader]
    finally:
        reader.close()


def _resize_frame(frame: np.ndarray, width: int) -> Image.Image:
    """Resize a frame to a fixed width while preserving aspect ratio."""
    image = Image.fromarray(frame).convert("RGB")
    if image.width == width:
        return image
    height = max(1, round(image.height * width / image.width))
    return image.resize((width, height), Image.Resampling.BICUBIC)


def _future_frames_from_generated(path: Path, *, cell_width: int) -> list[Image.Image]:
    """Extract predicted rollout frames from a generated benchmark video."""
    frames = _read_video_frames(path)
    future = frames[COND_FRAMES : COND_FRAMES + PREDICTION_HORIZON]
    if len(future) != PREDICTION_HORIZON:
        raise ValueError(f"Expected {PREDICTION_HORIZON} future frames in {path}, found {len(future)}")
    return [_resize_frame(frame, cell_width) for frame in future]


def _ground_truth_frames(path: Path, *, cell_width: int) -> list[Image.Image]:
    """Read the 8 GT future frames."""
    frames = _read_video_frames(path)[:PREDICTION_HORIZON]
    if len(frames) != PREDICTION_HORIZON:
        raise ValueError(f"Expected {PREDICTION_HORIZON} GT frames in {path}, found {len(frames)}")
    return [_resize_frame(frame, cell_width) for frame in frames]


def _difference_frames(gt_frames: list[Image.Image], pred_frames: list[Image.Image], *, gain: float) -> list[Image.Image]:
    """Create amplified absolute-difference frames."""
    diffs: list[Image.Image] = []
    for gt, pred in zip(gt_frames, pred_frames):
        gt_arr = np.asarray(gt).astype(np.float32)
        pred_arr = np.asarray(pred).astype(np.float32)
        diff = np.clip(np.abs(gt_arr - pred_arr) * gain, 0, 255).astype(np.uint8)
        diffs.append(Image.fromarray(diff).convert("RGB"))
    return diffs


def _draw_centered(draw: ImageDraw.ImageDraw, xy: tuple[int, int, int, int], text: str, font: ImageFont.ImageFont) -> None:
    """Draw centered text within a bounding box."""
    left, top, right, bottom = xy
    bbox = draw.textbbox((0, 0), text, font=font)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]
    x = left + (right - left - text_width) // 2
    y = top + (bottom - top - text_height) // 2
    draw.text((x, y), text, fill=(0, 0, 0), font=font)


def _compose_grid(
    rows: list[tuple[str, list[Image.Image]]],
    *,
    title: str,
    output_prefix: Path,
    row_label_width: int,
    header_height: int,
    row_gap: int,
    col_gap: int,
) -> None:
    """Compose rows of frames into a labeled qualitative figure."""
    if not rows:
        raise ValueError("No rows provided for qualitative figure.")
    frame_width, frame_height = rows[0][1][0].size
    for _, frames in rows:
        if len(frames) != PREDICTION_HORIZON:
            raise ValueError("All rows must contain exactly 8 frames.")
        if any(frame.size != (frame_width, frame_height) for frame in frames):
            raise ValueError("All frames must have the same size after resizing.")

    title_font = _font(24, bold=True)
    label_font = _font(20, bold=True)
    small_font = _font(18, bold=False)
    width = row_label_width + PREDICTION_HORIZON * frame_width + (PREDICTION_HORIZON - 1) * col_gap
    height = header_height + len(rows) * frame_height + (len(rows) - 1) * row_gap
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)

    draw.text((row_label_width, 6), title, fill=(0, 0, 0), font=title_font)
    for index in range(PREDICTION_HORIZON):
        x = row_label_width + index * (frame_width + col_gap)
        _draw_centered(draw, (x, header_height - 28, x + frame_width, header_height), f"t+{index + 1}", small_font)

    for row_index, (label, frames) in enumerate(rows):
        y = header_height + row_index * (frame_height + row_gap)
        _draw_centered(draw, (0, y, row_label_width - 8, y + frame_height), label, label_font)
        for col_index, frame in enumerate(frames):
            x = row_label_width + col_index * (frame_width + col_gap)
            canvas.paste(frame, (x, y))

    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    png_path = output_prefix.with_suffix(".png")
    pdf_path = output_prefix.with_suffix(".pdf")
    canvas.save(png_path)
    canvas.save(pdf_path, "PDF", resolution=300.0)


def _default_prefix_for_clip(clip_id: str, clip_ids: list[str], use_difference: bool) -> str:
    """Return qualitative_clipN style prefix for default clips."""
    suffix = "_difference" if use_difference else ""
    if clip_id in DEFAULT_CLIPS:
        return f"qualitative_clip{DEFAULT_CLIPS.index(clip_id) + 1}{suffix}"
    return f"qualitative_{clip_id}{suffix}"


def build_figure_for_clip(
    clip_id: str,
    *,
    results_root: Path,
    clip_bank_root: Path,
    models: list[str],
    overrides: dict[str, Path],
    output_prefix: Path,
    use_difference: bool,
    cell_width: int,
    diff_gain: float,
) -> None:
    """Build one qualitative figure for a selected clip."""
    selected: dict[str, SelectedRun] = {}
    for model_key in models:
        if model_key in overrides:
            selected[model_key] = _resolve_override(overrides[model_key], model_key, results_root)
        else:
            run = _find_latest_run(results_root, clip_id, model_key)
            if run is None:
                raise FileNotFoundError(f"No successful run found for model={model_key}, clip_id={clip_id}")
            selected[model_key] = run

    gt_video = _ground_truth_video(clip_id, clip_bank_root)
    gt_frames = _ground_truth_frames(gt_video, cell_width=cell_width)
    pred_frames = {
        model_key: _future_frames_from_generated(run.output_video, cell_width=cell_width)
        for model_key, run in selected.items()
    }

    rows: list[tuple[str, list[Image.Image]]] = [("GT", gt_frames)]
    if use_difference:
        for model_key in models:
            rows.append((MODEL_LABELS[model_key], pred_frames[model_key]))
        for model_key in models:
            rows.append((f"DIFF {MODEL_LABELS[model_key]}", _difference_frames(gt_frames, pred_frames[model_key], gain=diff_gain)))
    else:
        for model_key in models:
            rows.append((MODEL_LABELS[model_key], pred_frames[model_key]))

    print(f"Clip: {clip_id}")
    print(f"GT: {gt_video}")
    for model_key in models:
        run = selected[model_key]
        print(f"{MODEL_LABELS[model_key]}: {run.result_json} ({run.timestamp}, {run.model_run_key})")
    print(f"Writing: {output_prefix.with_suffix('.png')}")
    print(f"Writing: {output_prefix.with_suffix('.pdf')}")

    _compose_grid(
        rows,
        title=clip_id,
        output_prefix=output_prefix,
        row_label_width=190 if not use_difference else 230,
        header_height=58,
        row_gap=4,
        col_gap=3,
    )


def build_parser() -> argparse.ArgumentParser:
    """Build CLI parser."""
    parser = argparse.ArgumentParser(description="Create qualitative paper figures from existing run artifacts.")
    parser.add_argument("--clip-id", action="append", default=[], help="Clip id to render. Repeat for multiple clips.")
    parser.add_argument("--results-root", default="results", help="Top-level results directory.")
    parser.add_argument("--clip-bank-root", default="clip_bank", help="Clip bank root containing GT videos.")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS, choices=sorted(MODEL_LABELS), help="Models to include.")
    parser.add_argument("--output-prefix", default=None, help="Output prefix. For multiple clips, _1, _2 suffixes are added.")
    parser.add_argument("--figures-dir", default="outputs/figures", help="Default output directory when --output-prefix is omitted.")
    parser.add_argument("--use-difference", action="store_true", help="Append model-vs-GT difference-map rows.")
    parser.add_argument("--override", action="append", default=[], help="Explicit MODEL=RUN_DIR_OR_RESULT_JSON override.")
    parser.add_argument("--cell-width", type=int, default=220, help="Rendered width of each rollout frame in pixels.")
    parser.add_argument("--diff-gain", type=float, default=3.0, help="Brightness gain for absolute-difference rows.")
    return parser


def main() -> None:
    """CLI entry point."""
    args = build_parser().parse_args()
    clip_ids = args.clip_id or DEFAULT_CLIPS
    models = args.models
    if args.use_difference and args.models == DEFAULT_MODELS:
        models = DIFFERENCE_MODELS
    overrides = _parse_overrides(args.override)
    results_root = Path(args.results_root).expanduser()
    clip_bank_root = Path(args.clip_bank_root).expanduser()

    for index, clip_id in enumerate(clip_ids, start=1):
        if args.output_prefix:
            prefix = Path(args.output_prefix)
            if len(clip_ids) > 1:
                prefix = prefix.with_name(f"{prefix.name}_{index}")
        else:
            prefix = Path(args.figures_dir) / _default_prefix_for_clip(clip_id, clip_ids, args.use_difference)
        build_figure_for_clip(
            clip_id,
            results_root=results_root,
            clip_bank_root=clip_bank_root,
            models=models,
            overrides=overrides,
            output_prefix=prefix,
            use_difference=args.use_difference,
            cell_width=args.cell_width,
            diff_gain=args.diff_gain,
        )


if __name__ == "__main__":
    main()
