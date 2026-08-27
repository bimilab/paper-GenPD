"""Run and measure a single LTX benchmark case."""

from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

import torch

from .metrics import (
    Timer,
    compute_framewise_absolute_difference,
    compute_rollout_timing_metrics,
    compute_timing_metrics,
)
from .output_manager import OutputManager, RunArtifacts
from .protocol import (
    DEFAULT_CONDITIONING_LENGTH,
    RolloutModelWrapper,
    RolloutPredictionRequest,
    RolloutProtocolConfig,
)
from .utils import find_existing_path, resolve_repo_path, setup_logger


@dataclass
class BenchmarkCase:
    """Inputs for a single benchmark run."""

    model_config_path: str | Path
    height: int
    width: int
    num_frames: int
    conditioning_media_paths: Sequence[str | Path]
    conditioning_start_frames: Sequence[int]
    prompt: str = ""
    seed: int = 171198
    output_dir: Optional[str | Path] = None
    gt_video: Optional[str | Path] = None
    compare: bool = False
    compare_with_difference: bool = False
    input_media_path: Optional[str | Path] = None
    frame_rate: int = 30
    conditioning_frame_count: Optional[int] = None
    conditioning_length: Optional[int] = None
    prediction_horizon: Optional[int] = None
    metadata: dict[str, Any] = field(default_factory=dict)


class BenchmarkRunner:
    """Execute a benchmark case and persist the result."""

    def __init__(self, output_manager: OutputManager, inference_wrapper: Optional[RolloutModelWrapper] = None) -> None:
        self.output_manager = output_manager
        if inference_wrapper is None:
            from .inference_wrapper import LTXInferenceWrapper

            inference_wrapper = LTXInferenceWrapper()
        self.inference_wrapper = inference_wrapper

    def run_case(self, case: BenchmarkCase) -> dict[str, Any]:
        """Run one benchmark case and return a structured result."""
        model_run_key = self._model_run_key(case)
        clip_id = self._clip_id(case)
        artifacts = self.output_manager.create_run_artifacts(model_run_key, clip_id)
        logger = setup_logger(f"benchmark.{artifacts.run_id}", artifacts.log_file)
        logger.info("Starting benchmark run: %s / %s", model_run_key, clip_id)

        protocol = self._protocol_for_case(case)
        result = self._build_base_result(case, artifacts, protocol)

        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()

            with Timer() as timer:
                prediction_result = self.inference_wrapper.predict_rollout(
                    RolloutPredictionRequest(
                        pipeline_config=case.model_config_path,
                        prompt=case.prompt,
                        conditioning_media_paths=case.conditioning_media_paths,
                        conditioning_start_frames=case.conditioning_start_frames,
                        height=case.height,
                        width=case.width,
                        seed=case.seed,
                        output_path=case.output_dir or artifacts.output_dir,
                        protocol=protocol,
                        input_media_path=case.input_media_path,
                        frame_rate=case.frame_rate,
                    )
                )

            timing = compute_timing_metrics(timer.result.elapsed_sec, case.num_frames)
            result.update(timing)
            result.update(compute_rollout_timing_metrics(timer.result.elapsed_sec, protocol.prediction_horizon))
            output_video = self._finalize_generated_video(
                output_file=prediction_result.output_file,
                artifacts=artifacts,
            )
            result["output_video"] = output_video
            result["inference_metadata"] = prediction_result.metadata
            result["status"] = "success"
            result["max_vram_gb"] = self._peak_vram_gb()

            if case.gt_video and output_video:
                gt_metrics = compute_framewise_absolute_difference(
                    output_video,
                    resolve_repo_path(case.gt_video) or Path(case.gt_video),
                    conditioning_length=protocol.conditioning_length,
                    prediction_horizon=protocol.prediction_horizon,
                )
                result.update(gt_metrics)

            if case.compare and case.gt_video and output_video:
                result["comparison_outputs"] = self._run_optional_comparisons(
                    artifacts=artifacts,
                    generated_video=Path(output_video),
                    gt_video=resolve_repo_path(case.gt_video) or Path(case.gt_video),
                    cond_frames=protocol.conditioning_length,
                    compare_with_difference=case.compare_with_difference,
                    logger=logger,
                )

            logger.info("Benchmark run completed successfully in %.3f sec", timer.result.elapsed_sec)
        except RuntimeError as exc:
            if self._is_cuda_oom(exc):
                logger.exception("Benchmark run failed with CUDA OOM")
                result["status"] = "failed"
                result["error"] = f"CUDA OOM: {exc}"
                result["max_vram_gb"] = self._peak_vram_gb()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            else:
                logger.exception("Benchmark run failed")
                result["status"] = "failed"
                result["error"] = str(exc)
                result["max_vram_gb"] = self._peak_vram_gb()
        except Exception as exc:  # noqa: BLE001
            logger.exception("Benchmark run failed")
            result["status"] = "failed"
            result["error"] = str(exc)
            result["max_vram_gb"] = self._peak_vram_gb()

        self.output_manager.save_result(artifacts, result)
        return result

    def _build_base_result(
        self,
        case: BenchmarkCase,
        artifacts: RunArtifacts,
        protocol: RolloutProtocolConfig,
    ) -> dict[str, Any]:
        experiment_id = case.metadata.get("experiment", {}).get("experiment_id")
        return {
            "status": "running",
            "experiment_id": experiment_id,
            "clip_id": artifacts.clip_id,
            "model_run_key": artifacts.model_run_key,
            "model": str(resolve_repo_path(case.model_config_path) or case.model_config_path),
            "resolution": [case.height, case.width],
            "num_frames": case.num_frames,
            "conditioning_length": protocol.conditioning_length,
            "prediction_horizon": protocol.prediction_horizon,
            "rollout_protocol": {
                "conditioning_length": protocol.conditioning_length,
                "prediction_horizon": protocol.prediction_horizon,
                "total_frames": protocol.total_frames,
            },
            "conditioning_media_paths": [
                str(resolve_repo_path(path) or path) for path in case.conditioning_media_paths
            ],
            "conditioning_start_frames": list(case.conditioning_start_frames),
            "conditioning_frame_count": protocol.conditioning_length,
            "prompt": case.prompt,
            "seed": case.seed,
            "total_time_sec": None,
            "time_per_frame_ms": None,
            "fps_equivalent": None,
            "rollout_sec_per_frame": None,
            "rollout_time_per_frame_ms": None,
            "rollout_fps_equivalent": None,
            "max_vram_gb": None,
            "output_video": None,
            "log_file": str(artifacts.log_file),
            "result_json": str(artifacts.result_json),
            "run_dir": str(artifacts.run_dir),
            **case.metadata,
        }

    def _model_run_key(self, case: BenchmarkCase) -> str:
        """Build the stable model-settings key for artifact layout."""
        return self.model_run_key_for_case(case)

    @staticmethod
    def model_run_key_for_case(case: BenchmarkCase) -> str:
        """Build the stable model-settings key for artifact layout."""
        return (
            f"{Path(case.model_config_path).stem}_{case.height}x{case.width}"
            f"_{case.num_frames}f_seed{case.seed}"
        )

    def _clip_id(self, case: BenchmarkCase) -> str:
        """Resolve the clip id for this run, falling back for manual runs."""
        return self.clip_id_for_case(case)

    @staticmethod
    def clip_id_for_case(case: BenchmarkCase) -> str:
        """Resolve the clip id for this run, falling back for manual runs."""
        clip_id = case.metadata.get("experiment", {}).get("clip_id") or case.metadata.get("clip_id")
        return str(clip_id) if clip_id else "manual"

    def _protocol_for_case(self, case: BenchmarkCase) -> RolloutProtocolConfig:
        """Resolve the common rollout protocol for this case."""
        experiment = case.metadata.get("experiment", {})
        conditioning_length = (
            case.conditioning_length
            or case.conditioning_frame_count
            or experiment.get("conditioning_length")
            or experiment.get("cond_frames")
            or DEFAULT_CONDITIONING_LENGTH
        )
        prediction_horizon = (
            case.prediction_horizon
            or experiment.get("prediction_horizon")
            or experiment.get("gt_frames")
            or max(1, case.num_frames - int(conditioning_length))
        )
        protocol = RolloutProtocolConfig(
            conditioning_length=int(conditioning_length),
            prediction_horizon=int(prediction_horizon),
        )
        if case.num_frames != protocol.total_frames:
            raise ValueError(
                "Benchmark protocol mismatch: num_frames must equal conditioning_length + prediction_horizon. "
                f"num_frames={case.num_frames}, conditioning_length={protocol.conditioning_length}, "
                f"prediction_horizon={protocol.prediction_horizon}."
            )
        return protocol

    def _finalize_generated_video(
        self,
        *,
        output_file: str | Path | None,
        artifacts: RunArtifacts,
    ) -> Optional[str]:
        """Rename the generated video to the clip-prefixed convention."""
        if output_file is None:
            return None

        source_path = Path(output_file)
        target_path = artifacts.output_dir / f"{artifacts.clip_id}__generated{source_path.suffix.lower() or '.mp4'}"
        if source_path.resolve() == target_path.resolve():
            return str(target_path)

        if target_path.exists():
            target_path.unlink()
        source_path.replace(target_path)
        return str(target_path)

    def _peak_vram_gb(self) -> float:
        if not torch.cuda.is_available():
            return 0.0
        return float(torch.cuda.max_memory_allocated() / (1024**3))

    def _is_cuda_oom(self, exc: RuntimeError) -> bool:
        message = str(exc).lower()
        return "out of memory" in message or "cuda oom" in message

    def _run_optional_comparisons(
        self,
        *,
        artifacts: RunArtifacts,
        generated_video: Path,
        gt_video: Path,
        cond_frames: int,
        compare_with_difference: bool,
        logger: Any,
    ) -> dict[str, Any]:
        script_dir_candidates = [
            "scripts",
        ]
        side_by_side = find_existing_path(
            [Path(folder) / "compare_videos_side_by_side.py" for folder in script_dir_candidates]
        )
        with_difference = find_existing_path(
            [Path(folder) / "compare_videos_side_by_side_w_difference.py" for folder in script_dir_candidates]
        )

        outputs: dict[str, Any] = {}
        if side_by_side:
            out_video = artifacts.comparisons_dir / f"{artifacts.clip_id}__side_by_side.mp4"
            out_grid = artifacts.comparisons_dir / f"{artifacts.clip_id}__side_by_side_grid.png"
            try:
                self._run_subprocess(
                    [
                        sys.executable,
                        str(side_by_side),
                        "--gt",
                        str(gt_video),
                        "--gen",
                        str(generated_video),
                        "--cond-frames",
                        str(cond_frames),
                        "--out",
                        str(out_video),
                        "--grid-out",
                        str(out_grid),
                    ],
                    logger,
                )
                outputs["side_by_side_video"] = str(out_video)
                outputs["side_by_side_grid"] = str(out_grid)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Side-by-side comparison failed: %s", exc)
                outputs["side_by_side_error"] = str(exc)

        if compare_with_difference and with_difference:
            out_video = artifacts.comparisons_dir / f"{artifacts.clip_id}__difference_view.mp4"
            out_grid = artifacts.comparisons_dir / f"{artifacts.clip_id}__difference_grid.png"
            try:
                self._run_subprocess(
                    [
                        sys.executable,
                        str(with_difference),
                        "--gt",
                        str(gt_video),
                        "--gen",
                        str(generated_video),
                        "--cond-frames",
                        str(cond_frames),
                        "--out",
                        str(out_video),
                        "--grid-out",
                        str(out_grid),
                    ],
                    logger,
                )
                outputs["difference_video"] = str(out_video)
                outputs["difference_grid"] = str(out_grid)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Difference comparison failed: %s", exc)
                outputs["difference_error"] = str(exc)

        return outputs

    def _run_subprocess(self, cmd: list[str], logger: Any) -> None:
        logger.info("Running helper script: %s", " ".join(cmd))
        completed = subprocess.run(cmd, check=True, capture_output=True, text=True)
        if completed.stdout.strip():
            logger.info("Helper stdout: %s", completed.stdout.strip())
        if completed.stderr.strip():
            logger.warning("Helper stderr: %s", completed.stderr.strip())
