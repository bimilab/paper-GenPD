"""Model-wrapper selection from benchmark config files."""

from __future__ import annotations

from pathlib import Path

from .protocol import RolloutModelWrapper
from .utils import read_yaml, resolve_repo_path


class SVDInferenceWrapper:
    """Lazy SVD wrapper proxy that avoids importing optional inference packages."""

    def predict_rollout(self, *args, **kwargs):
        from .svd_wrapper import SVDInferenceWrapper as _SVDInferenceWrapper

        return _SVDInferenceWrapper().predict_rollout(*args, **kwargs)


class WanI2VInferenceWrapper:
    """Lazy Wan I2V wrapper proxy that avoids importing optional inference packages."""

    def predict_rollout(self, *args, **kwargs):
        from .wan_i2v_wrapper import WanI2VInferenceWrapper as _WanI2VInferenceWrapper

        return _WanI2VInferenceWrapper().predict_rollout(*args, **kwargs)


class WanVACEInferenceWrapper:
    """Lazy Wan VACE wrapper proxy that avoids importing optional inference packages."""

    def predict_rollout(self, *args, **kwargs):
        from .wan_wrapper import WanVACEInferenceWrapper as _WanVACEInferenceWrapper

        return _WanVACEInferenceWrapper().predict_rollout(*args, **kwargs)


class LTXInferenceWrapper:
    """Lazy LTX wrapper proxy that avoids importing optional inference packages."""

    def predict_rollout(self, *args, **kwargs):
        from .inference_wrapper import LTXInferenceWrapper as _LTXInferenceWrapper

        return _LTXInferenceWrapper().predict_rollout(*args, **kwargs)


def wrapper_from_model_config(model_config_path: str | Path) -> RolloutModelWrapper:
    """Instantiate the model wrapper requested by a config file."""
    resolved = resolve_repo_path(model_config_path) or Path(model_config_path)
    config = read_yaml(resolved) if resolved.exists() else {}
    family = str(
        (config or {}).get("model_family")
        or (config or {}).get("model_type")
        or (config or {}).get("wrapper")
        or ""
    ).strip().lower()

    if family in {"svd", "stable-video-diffusion", "stable_video_diffusion"}:
        return SVDInferenceWrapper()

    if family in {"wan", "wan-vace", "wan_vace"}:
        task = str((config or {}).get("wan_task") or (config or {}).get("model_type") or "").strip().lower()
        if task in {"i2v", "image-to-video", "image_to_video"}:
            return WanI2VInferenceWrapper()

        return WanVACEInferenceWrapper()

    return LTXInferenceWrapper()
