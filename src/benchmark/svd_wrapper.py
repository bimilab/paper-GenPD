"""Stable Video Diffusion rollout wrapper for predictive-display benchmarks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image

from .protocol import RolloutPredictionRequest, RolloutPredictionResult
from .utils import ensure_dir, read_yaml, resolve_repo_path


class SVDInferenceWrapper:
    """Run SVD as a single-frame-conditioned rollout baseline.

    Fairness caveat: SVD is image-to-video, so it receives only the final
    conditioning frame even though the benchmark clip provides 9 frames.
    """

    def predict_rollout(self, request: RolloutPredictionRequest) -> RolloutPredictionResult:
        """Generate exactly ``prediction_horizon`` future frames from I_9."""
        config = self._load_config(request.pipeline_config)
        output_dir = ensure_dir(resolve_repo_path(request.output_path) or Path(request.output_path))

        conditioning_frames = self._load_conditioning_frames(request.conditioning_media_paths)
        if len(conditioning_frames) < request.protocol.conditioning_length:
            raise ValueError(
                "SVD requires the full conditioning sequence so it can select the final frame. "
                f"Expected at least {request.protocol.conditioning_length} frames, found {len(conditioning_frames)}."
            )

        resized_conditioning = [
            self._resize_frame(frame, width=request.width, height=request.height)
            for frame in conditioning_frames[: request.protocol.conditioning_length]
        ]
        final_conditioning_image = Image.fromarray(resized_conditioning[-1]).convert("RGB")

        pipe = self._load_pipeline(config)
        generator = torch.Generator(device="cpu").manual_seed(request.seed)

        output = pipe(
            final_conditioning_image,
            height=request.height,
            width=request.width,
            num_frames=request.protocol.prediction_horizon,
            num_inference_steps=int(config.get("num_inference_steps", 25)),
            decode_chunk_size=int(config.get("decode_chunk_size", 8)),
            generator=generator,
            fps=int(config.get("fps", request.frame_rate)),
            motion_bucket_id=int(config.get("motion_bucket_id", 127)),
            noise_aug_strength=float(config.get("noise_aug_strength", 0.02)),
        )

        predicted_frames = [
            self._pil_to_array(frame, width=request.width, height=request.height)
            for frame in output.frames[0][: request.protocol.prediction_horizon]
        ]
        if len(predicted_frames) != request.protocol.prediction_horizon:
            raise ValueError(
                "SVD returned an unexpected number of frames. "
                f"Expected {request.protocol.prediction_horizon}, got {len(predicted_frames)}."
            )

        # Keep the generated video format compatible with LTX runs: first the
        # real conditioning frames, then the model-predicted future rollout.
        combined_frames = resized_conditioning + predicted_frames
        output_file = output_dir / "svd_rollout.mp4"
        imageio.mimsave(output_file, combined_frames, fps=request.frame_rate, macro_block_size=1)

        return RolloutPredictionResult(
            output_file=str(output_file),
            metadata={
                "model_family": "svd",
                "model_id": config.get("model_id", "stabilityai/stable-video-diffusion-img2vid-xt-1-1"),
                "conditioning_used": "last_frame_only",
                "conditioning_frame_index": request.protocol.conditioning_length - 1,
                "conditioning_frames_available": len(conditioning_frames),
                "prediction_horizon": request.protocol.prediction_horizon,
                "output_file": str(output_file),
                "config": config,
            },
        )

    def _load_config(self, pipeline_config: str | Path) -> dict[str, Any]:
        resolved = resolve_repo_path(pipeline_config) or Path(pipeline_config)
        if not resolved.exists():
            raise FileNotFoundError(f"SVD config not found: {pipeline_config}")
        config = read_yaml(resolved) or {}
        if str(config.get("model_family", "")).lower() not in {"svd", "stable-video-diffusion", "stable_video_diffusion"}:
            raise ValueError(f"Config is not an SVD config: {pipeline_config}")
        return dict(config)

    def _load_pipeline(self, config: dict[str, Any]) -> Any:
        try:
            from diffusers import StableVideoDiffusionPipeline
        except ImportError as exc:
            raise ImportError(
                "Stable Video Diffusion support requires diffusers. Install with: "
                "pip install 'diffusers[torch]' transformers accelerate safetensors"
            ) from exc

        model_id = str(config.get("model_id", "stabilityai/stable-video-diffusion-img2vid-xt-1-1"))
        dtype_name = str(config.get("torch_dtype", "float16"))
        torch_dtype = getattr(torch, dtype_name)
        variant = config.get("variant", "fp16")

        pipe = StableVideoDiffusionPipeline.from_pretrained(
            model_id,
            torch_dtype=torch_dtype,
            variant=variant,
        )
        if bool(config.get("enable_model_cpu_offload", True)) and torch.cuda.is_available():
            pipe.enable_model_cpu_offload()
        elif torch.cuda.is_available():
            pipe.to("cuda")
        else:
            pipe.to("cpu")

        if bool(config.get("enable_forward_chunking", True)):
            pipe.unet.enable_forward_chunking()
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
            raise ValueError("No conditioning frames were found for SVD inference.")
        return frames

    def _resize_frame(self, frame: np.ndarray, *, width: int, height: int) -> np.ndarray:
        image = Image.fromarray(frame.astype(np.uint8)).convert("RGB")
        if image.size != (width, height):
            image = image.resize((width, height), Image.Resampling.BICUBIC)
        return np.asarray(image)

    def _pil_to_array(self, frame: Image.Image | np.ndarray, *, width: int, height: int) -> np.ndarray:
        if isinstance(frame, Image.Image):
            image = frame.convert("RGB")
        else:
            image = Image.fromarray(np.asarray(frame).astype(np.uint8)).convert("RGB")
        if image.size != (width, height):
            image = image.resize((width, height), Image.Resampling.BICUBIC)
        return np.asarray(image)
