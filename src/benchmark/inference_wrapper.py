"""Thin wrapper around the installed ``ltx_video`` inference API."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Optional, Sequence

from ltx_video.inference import InferenceConfig, infer

from .protocol import RolloutPredictionRequest, RolloutPredictionResult
from .utils import ensure_dir, resolve_repo_path


class LTXInferenceWrapper:
    """Wrap upstream LTX inference while keeping the local interface stable."""

    def predict_rollout(self, request: RolloutPredictionRequest) -> RolloutPredictionResult:
        """Generate a rollout using LTX's conditioned video generation API."""
        result = self.run(
            pipeline_config=request.pipeline_config,
            prompt=request.prompt,
            conditioning_media_paths=request.conditioning_media_paths,
            conditioning_start_frames=request.conditioning_start_frames,
            height=request.height,
            width=request.width,
            num_frames=request.protocol.total_frames,
            seed=request.seed,
            output_path=request.output_path,
            input_media_path=request.input_media_path,
            frame_rate=request.frame_rate,
        )
        return RolloutPredictionResult(
            output_file=str(result["output_file"]) if result.get("output_file") else None,
            metadata=result,
        )

    def run(
        self,
        pipeline_config: str | Path,
        prompt: str,
        conditioning_media_paths: Optional[Sequence[str | Path]],
        conditioning_start_frames: Optional[Sequence[int]],
        height: int,
        width: int,
        num_frames: int,
        seed: int,
        output_path: str | Path,
        *,
        input_media_path: Optional[str | Path] = None,
        frame_rate: int = 30,
        offload_to_cpu: bool = True,
        negative_prompt: str = "worst quality, inconsistent motion, blurry, jittery, distorted",
    ) -> dict[str, object]:
        """Run LTX inference and return metadata about produced files."""
        resolved_output = resolve_repo_path(output_path)
        output_dir = ensure_dir(resolved_output if resolved_output else Path(output_path))
        before_files = {path.name for path in output_dir.iterdir()} if output_dir.exists() else set()

        config = InferenceConfig(
            prompt=prompt,
            output_path=str(output_dir),
            pipeline_config=str(resolve_repo_path(pipeline_config) or pipeline_config),
            seed=seed,
            height=height,
            width=width,
            num_frames=num_frames,
            frame_rate=frame_rate,
            offload_to_cpu=offload_to_cpu,
            negative_prompt=negative_prompt,
            input_media_path=str(resolve_repo_path(input_media_path)) if input_media_path else None,
            conditioning_media_paths=[
                str(resolve_repo_path(path) or path) for path in (conditioning_media_paths or [])
            ]
            or None,
            conditioning_start_frames=list(conditioning_start_frames or []) or None,
        )

        if conditioning_media_paths and not conditioning_start_frames:
            raise ValueError("conditioning_start_frames must be provided if conditioning_media_paths is used")

        if conditioning_start_frames and not conditioning_media_paths:
            raise ValueError("conditioning_media_paths must be provided if conditioning_start_frames is used")

        infer(config)

        after_files = sorted(output_dir.iterdir(), key=lambda path: path.stat().st_mtime)
        new_files = [path for path in after_files if path.name not in before_files]
        output_file = next(
            (path for path in reversed(new_files) if path.suffix.lower() == ".mp4"),
            None
        )
        if output_file is None:
            output_file = next(
                (path for path in reversed(after_files) if path.suffix.lower() == ".mp4"),
                None
            )

        return {
            "config": asdict(config),
            "output_dir": str(output_dir),
            "output_file": str(output_file) if output_file else None,
        }
