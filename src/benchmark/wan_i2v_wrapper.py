"""Wan image-to-video rollout wrapper for predictive-display benchmarks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image

from .protocol import RolloutPredictionRequest, RolloutPredictionResult
from .utils import ensure_dir, read_yaml, resolve_repo_path


class WanI2VInferenceWrapper:
    """Run a Wan image-to-video model as a last-frame-conditioned baseline.

    Fairness caveat: this baseline receives the same 9-frame conditioning clip
    as every model, but Wan I2V uses only the final frame (`I_9`) internally.
    """

    def predict_rollout(self, request: RolloutPredictionRequest) -> RolloutPredictionResult:
        """Generate exactly ``prediction_horizon`` future frames from the final conditioning frame."""
        config = self._load_config(request.pipeline_config)
        output_dir = ensure_dir(resolve_repo_path(request.output_path) or Path(request.output_path))

        conditioning_frames = self._load_conditioning_frames(request.conditioning_media_paths)
        if len(conditioning_frames) < request.protocol.conditioning_length:
            raise ValueError(
                "Wan I2V requires the full conditioning sequence so it can select the final frame. "
                f"Expected at least {request.protocol.conditioning_length} frames, found {len(conditioning_frames)}."
            )

        resized_conditioning = [
            self._resize_frame(frame, width=request.width, height=request.height)
            for frame in conditioning_frames[: request.protocol.conditioning_length]
        ]
        final_conditioning_image = Image.fromarray(resized_conditioning[-1]).convert("RGB")

        native_num_frames = self._native_num_frames(request.protocol.prediction_horizon)
        pipe = self._load_pipeline(config)
        generator = torch.Generator(device="cpu").manual_seed(request.seed)

        output = pipe(
            image=final_conditioning_image,
            prompt=request.prompt,
            negative_prompt=str(config.get("negative_prompt", "")),
            height=request.height,
            width=request.width,
            num_frames=native_num_frames,
            num_inference_steps=int(config.get("num_inference_steps", 30)),
            guidance_scale=float(config.get("guidance_scale", 5.0)),
            generator=generator,
            output_type=str(config.get("output_type", "pil")),
        )

        native_frames = [
            self._frame_to_array(frame, width=request.width, height=request.height)
            for frame in output.frames[0][:native_num_frames]
        ]
        if len(native_frames) < request.protocol.prediction_horizon + 1:
            raise ValueError(
                "Wan I2V returned too few frames for rollout extraction. "
                f"Expected at least {request.protocol.prediction_horizon + 1}, got {len(native_frames)}."
            )

        # Wan I2V output is anchored by the conditioning image. Drop that first
        # native frame so benchmark frame 10 maps to predicted rollout step 1.
        predicted_frames = native_frames[1 : 1 + request.protocol.prediction_horizon]
        if len(predicted_frames) != request.protocol.prediction_horizon:
            raise ValueError(
                "Wan I2V rollout extraction failed. "
                f"Expected {request.protocol.prediction_horizon} future frames, got {len(predicted_frames)}."
            )

        combined_frames = resized_conditioning + predicted_frames
        output_file = output_dir / "wan_i2v_rollout.mp4"
        imageio.mimsave(output_file, combined_frames, fps=request.frame_rate, macro_block_size=1)

        return RolloutPredictionResult(
            output_file=str(output_file),
            metadata={
                "model_family": "wan",
                "wan_task": "i2v",
                "model_id": config.get("model_id", "engineerA314/Wan2.1-Fun-V1.1-1.3B-InP-Diffusers"),
                "conditioning_used": "last_frame_only",
                "conditioning_frame_index": request.protocol.conditioning_length - 1,
                "conditioning_frames_available": len(conditioning_frames),
                "prediction_horizon": request.protocol.prediction_horizon,
                "native_num_frames": native_num_frames,
                "native_first_frame_discarded": True,
                "output_file": str(output_file),
                "config": config,
            },
        )

    def _load_config(self, pipeline_config: str | Path) -> dict[str, Any]:
        resolved = resolve_repo_path(pipeline_config) or Path(pipeline_config)
        if not resolved.exists():
            raise FileNotFoundError(f"Wan I2V config not found: {pipeline_config}")
        config = read_yaml(resolved) or {}
        family = str(config.get("model_family", "")).lower()
        task = str(config.get("wan_task", config.get("model_type", ""))).lower()
        if family != "wan" or task not in {"i2v", "image-to-video", "image_to_video"}:
            raise ValueError(f"Config is not a Wan I2V config: {pipeline_config}")
        return dict(config)

    def _native_num_frames(self, prediction_horizon: int) -> int:
        native_num_frames = prediction_horizon + 1
        if (native_num_frames - 1) % 4 != 0:
            raise ValueError(
                "Wan I2V native generation expects prediction_horizon + 1 to follow 4*k+1. "
                f"prediction_horizon={prediction_horizon}, native_num_frames={native_num_frames}."
            )
        return native_num_frames

    def _load_pipeline(self, config: dict[str, Any]) -> Any:
        try:
            from diffusers import WanImageToVideoPipeline
        except ImportError as exc:
            raise ImportError(
                "Wan I2V support requires Diffusers with WanImageToVideoPipeline support. "
                "Install with: pip install -r requirements-wan.txt"
            ) from exc

        model_id = str(config.get("model_id", "engineerA314/Wan2.1-Fun-V1.1-1.3B-InP-Diffusers"))
        torch_dtype = getattr(torch, str(config.get("torch_dtype", "bfloat16")))

        pipe = WanImageToVideoPipeline.from_pretrained(model_id, torch_dtype=torch_dtype)
        if bool(config.get("enable_sequential_cpu_offload", False)) and torch.cuda.is_available():
            pipe.enable_sequential_cpu_offload()
        elif bool(config.get("enable_model_cpu_offload", True)) and torch.cuda.is_available():
            pipe.enable_model_cpu_offload()
        elif torch.cuda.is_available():
            pipe.to("cuda")
        else:
            pipe.to("cpu")
        return pipe

    def _load_conditioning_frames(self, media_paths: list[str | Path] | tuple[str | Path, ...]) -> list[np.ndarray]:
        frames: list[np.ndarray] = []
        for media_path in media_paths:
            resolved = resolve_repo_path(media_path) or Path(media_path)
            if not resolved.exists():
                raise FileNotFoundError(f"Conditioning media not found: {media_path}")
            reader = imageio.get_reader(str(resolved))
            try:
                frames.extend(np.asarray(frame)[..., :3] for frame in reader)
            finally:
                reader.close()
        if not frames:
            raise ValueError("No conditioning frames were found for Wan I2V inference.")
        return frames

    def _resize_frame(self, frame: np.ndarray, *, width: int, height: int) -> np.ndarray:
        image = Image.fromarray(frame.astype(np.uint8)).convert("RGB")
        if image.size != (width, height):
            image = image.resize((width, height), Image.Resampling.BICUBIC)
        return np.asarray(image)

    def _frame_to_array(self, frame: Image.Image | np.ndarray, *, width: int, height: int) -> np.ndarray:
        if isinstance(frame, Image.Image):
            image = frame.convert("RGB")
        else:
            array = np.asarray(frame)
            if np.issubdtype(array.dtype, np.floating):
                array = np.clip(array * 255.0 if array.max(initial=0.0) <= 1.0 else array, 0, 255)
            image = Image.fromarray(array.astype(np.uint8)).convert("RGB")
        if image.size != (width, height):
            image = image.resize((width, height), Image.Resampling.BICUBIC)
        return np.asarray(image)
