"""Wan VACE rollout wrapper for predictive-display benchmarks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image

from .protocol import RolloutPredictionRequest, RolloutPredictionResult
from .utils import ensure_dir, read_yaml, resolve_repo_path


class WanVACEInferenceWrapper:
    """Run Wan VACE as a video-conditioned rollout baseline.

    Fairness caveat: Wan VACE uses masked video conditioning rather than the
    exact same conditioning interface as LTX. The benchmark still gives it the
    same 9 observed frames and evaluates only the 8 generated future frames.
    """

    def predict_rollout(self, request: RolloutPredictionRequest) -> RolloutPredictionResult:
        """Generate the future rollout by masking frames after the conditioning window."""
        config = self._load_config(request.pipeline_config)
        self._validate_protocol(request)
        output_dir = ensure_dir(resolve_repo_path(request.output_path) or Path(request.output_path))

        conditioning_frames = self._load_conditioning_frames(request.conditioning_media_paths)
        if len(conditioning_frames) < request.protocol.conditioning_length:
            raise ValueError(
                "Wan VACE requires the full conditioning sequence. "
                f"Expected at least {request.protocol.conditioning_length} frames, found {len(conditioning_frames)}."
            )

        resized_conditioning = [
            self._resize_frame(frame, width=request.width, height=request.height)
            for frame in conditioning_frames[: request.protocol.conditioning_length]
        ]
        video, mask = self._build_video_and_mask(
            resized_conditioning,
            width=request.width,
            height=request.height,
            prediction_horizon=request.protocol.prediction_horizon,
            placeholder_rgb=int(config.get("placeholder_rgb", 128)),
        )

        pipe = self._load_pipeline(config)
        generator = torch.Generator(device="cpu").manual_seed(request.seed)

        output = pipe(
            video=video,
            mask=mask,
            prompt=request.prompt,
            negative_prompt=str(config.get("negative_prompt", "")),
            height=request.height,
            width=request.width,
            num_frames=request.protocol.total_frames,
            num_inference_steps=int(config.get("num_inference_steps", 30)),
            guidance_scale=float(config.get("guidance_scale", 5.0)),
            conditioning_scale=float(config.get("conditioning_scale", 1.0)),
            generator=generator,
            output_type=str(config.get("output_type", "pil")),
        )

        output_frames = [
            self._frame_to_array(frame, width=request.width, height=request.height)
            for frame in output.frames[0][: request.protocol.total_frames]
        ]
        if len(output_frames) != request.protocol.total_frames:
            raise ValueError(
                "Wan VACE returned an unexpected number of frames. "
                f"Expected {request.protocol.total_frames}, got {len(output_frames)}."
            )

        predicted_frames = output_frames[
            request.protocol.conditioning_length : request.protocol.total_frames
        ]
        if len(predicted_frames) != request.protocol.prediction_horizon:
            raise ValueError(
                "Wan VACE rollout extraction failed. "
                f"Expected {request.protocol.prediction_horizon} future frames, got {len(predicted_frames)}."
            )

        combined_frames = resized_conditioning + predicted_frames
        output_file = output_dir / "wan_vace_rollout.mp4"
        imageio.mimsave(output_file, combined_frames, fps=request.frame_rate, macro_block_size=1)

        return RolloutPredictionResult(
            output_file=str(output_file),
            metadata={
                "model_family": "wan",
                "wan_task": "vace",
                "model_id": config.get("model_id", "Wan-AI/Wan2.1-VACE-1.3B-diffusers"),
                "conditioning_used": "masked_video_first_9_frames",
                "conditioning_mask": "black for conditioning frames, white for future frames",
                "conditioning_frames_available": len(conditioning_frames),
                "conditioning_length": request.protocol.conditioning_length,
                "prediction_horizon": request.protocol.prediction_horizon,
                "native_num_frames": request.protocol.total_frames,
                "output_file": str(output_file),
                "config": config,
            },
        )

    def _load_config(self, pipeline_config: str | Path) -> dict[str, Any]:
        resolved = resolve_repo_path(pipeline_config) or Path(pipeline_config)
        if not resolved.exists():
            raise FileNotFoundError(f"Wan config not found: {pipeline_config}")
        config = read_yaml(resolved) or {}
        family = str(config.get("model_family", "")).lower()
        if family not in {"wan", "wan-vace", "wan_vace"}:
            raise ValueError(f"Config is not a Wan config: {pipeline_config}")
        task = str(config.get("wan_task", "vace")).lower()
        if task != "vace":
            raise ValueError(f"Unsupported Wan task {task!r}; only 'vace' is currently integrated.")
        return dict(config)

    def _validate_protocol(self, request: RolloutPredictionRequest) -> None:
        if (request.protocol.total_frames - 1) % 4 != 0:
            raise ValueError(
                "Wan video generation expects num_frames to follow 4*k+1. "
                f"The current rollout protocol has {request.protocol.total_frames} total frames."
            )

    def _load_pipeline(self, config: dict[str, Any]) -> Any:
        try:
            from diffusers import AutoencoderKLWan, WanVACEPipeline
            from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler
        except ImportError as exc:
            raise ImportError(
                "Wan VACE support requires Diffusers with Wan pipeline support. Install with: "
                "pip install -r requirements-wan.txt"
            ) from exc

        model_id = str(config.get("model_id", "Wan-AI/Wan2.1-VACE-1.3B-diffusers"))
        torch_dtype = getattr(torch, str(config.get("torch_dtype", "bfloat16")))
        vae_dtype = getattr(torch, str(config.get("vae_torch_dtype", "float32")))

        vae = AutoencoderKLWan.from_pretrained(model_id, subfolder="vae", torch_dtype=vae_dtype)
        pipe = WanVACEPipeline.from_pretrained(model_id, vae=vae, torch_dtype=torch_dtype)
        flow_shift = float(config.get("flow_shift", 3.0))
        pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config, flow_shift=flow_shift)

        if bool(config.get("enable_model_cpu_offload", True)) and torch.cuda.is_available():
            pipe.enable_model_cpu_offload()
        elif torch.cuda.is_available():
            pipe.to("cuda")
        else:
            pipe.to("cpu")
        return pipe

    def _build_video_and_mask(
        self,
        conditioning_frames: list[np.ndarray],
        *,
        width: int,
        height: int,
        prediction_horizon: int,
        placeholder_rgb: int,
    ) -> tuple[list[Image.Image], list[Image.Image]]:
        frames = [Image.fromarray(frame).convert("RGB") for frame in conditioning_frames]
        placeholder_value = max(0, min(255, placeholder_rgb))
        frames.extend(
            [Image.new("RGB", (width, height), (placeholder_value, placeholder_value, placeholder_value))]
            * prediction_horizon
        )

        mask_black = Image.new("L", (width, height), 0)
        mask_white = Image.new("L", (width, height), 255)
        mask = [mask_black] * len(conditioning_frames) + [mask_white] * prediction_horizon
        return frames, mask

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
            raise ValueError("No conditioning frames were found for Wan VACE inference.")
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
