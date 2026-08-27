"""Run full benchmark sweeps and aggregate outputs."""

from __future__ import annotations

import csv
import gc
import json
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import torch

from src.benchmark.output_manager import OutputManager, RunArtifacts
from src.benchmark.runner import BenchmarkCase, BenchmarkRunner
from src.benchmark.utils import ensure_dir, now_timestamp, repo_root, resolve_repo_path, setup_logger, write_json
from src.experiments.sweep_generator import generate_default_sweep, load_experiment_matrix_config


@dataclass
class SweepRunSummary:
    """High-level summary for a completed sweep."""

    timestamp: str
    total_runs: int
    successful_runs: int
    failed_runs: int
    csv_path: str
    json_path: str


class ExperimentRunner:
    """Orchestrate experiment sweeps and summary export."""

    def __init__(self, session_timestamp: Optional[str] = None) -> None:
        self.session_timestamp = session_timestamp or now_timestamp()
        self.output_manager = OutputManager(session_timestamp=self.session_timestamp)
        self.logger = setup_logger(
            "experiments.runner",
            ensure_dir(repo_root() / "logs" / self.session_timestamp) / "sweep.log",
        )

    def run(
        self,
        *,
        config_path: Optional[str | Path] = None,
        conditioning_media_paths: Optional[list[str]] = None,
        conditioning_start_frames: Optional[list[int]] = None,
        prompt: str = "",
    ) -> dict[str, Any]:
        """Execute a sweep and write aggregate summary artifacts."""
        matrix_config = load_experiment_matrix_config(config_path) if config_path else None
        experiments = matrix_config.experiments if matrix_config else generate_default_sweep()
        global_config = matrix_config.global_config if matrix_config else {}
        self._configure_output_manager(global_config)
        results: list[dict[str, Any]] = []

        self.logger.info("Running %d experiments with subprocess isolation", len(experiments))
        for index, experiment in enumerate(experiments, start=1):
            self.logger.info("Starting experiment %d/%d", index, len(experiments))
            result = self._run_experiment_subprocess(
                experiment,
                index=index,
                total=len(experiments),
                default_conditioning_media_paths=conditioning_media_paths or [],
                default_conditioning_start_frames=conditioning_start_frames or [],
                default_prompt=prompt or str(global_config.get("prompt", "")),
                default_seed=int(global_config.get("seed", 171198)),
                default_compare=bool(global_config.get("compare", False)),
                default_compare_with_difference=bool(global_config.get("compare_with_difference", False)),
            )
            results.append(result)
            self._post_subprocess_cleanup()

        return self._write_summary(results)

    def _run_experiment_subprocess(
        self,
        experiment: dict[str, Any],
        *,
        index: int,
        total: int,
        default_conditioning_media_paths: list[str],
        default_conditioning_start_frames: list[int],
        default_prompt: str,
        default_seed: int,
        default_compare: bool,
        default_compare_with_difference: bool,
    ) -> dict[str, Any]:
        """Launch one experiment in a fresh subprocess and collect its result."""
        case = self._case_from_experiment(
            experiment,
            default_conditioning_media_paths=default_conditioning_media_paths,
            default_conditioning_start_frames=default_conditioning_start_frames,
            default_prompt=default_prompt,
            default_seed=default_seed,
            default_compare=default_compare,
            default_compare_with_difference=default_compare_with_difference,
        )
        artifacts = self._artifacts_for_case(case)
        cmd = self._build_run_subprocess_cmd(case, experiment)
        self.logger.info(
            "Launching subprocess for experiment %d/%d: %s",
            index,
            total,
            " ".join(cmd),
        )
        completed = subprocess.run(
            cmd,
            cwd=str(repo_root()),
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.stdout.strip():
            self.logger.info(
                "Experiment %s stdout: %s",
                experiment.get("experiment_id", index),
                completed.stdout.strip(),
            )
        if completed.stderr.strip():
            self.logger.warning(
                "Experiment %s stderr: %s",
                experiment.get("experiment_id", index),
                completed.stderr.strip(),
            )

        return self._load_child_result(
            artifacts=artifacts,
            experiment=experiment,
            completed=completed,
        )

    def _case_from_experiment(
        self,
        experiment: dict[str, Any],
        *,
        default_conditioning_media_paths: list[str],
        default_conditioning_start_frames: list[int],
        default_prompt: str,
        default_seed: int,
        default_compare: bool,
        default_compare_with_difference: bool,
    ) -> BenchmarkCase:
        conditioning_media_paths = experiment.get("conditioning_media_paths")
        if conditioning_media_paths is None and experiment.get("conditioning_video"):
            conditioning_media_paths = [experiment["conditioning_video"]]
        conditioning_media_paths = conditioning_media_paths or default_conditioning_media_paths
        conditioning_start_frames = experiment.get(
            "conditioning_start_frames",
            default_conditioning_start_frames if default_conditioning_start_frames else None,
        )
        if conditioning_start_frames is None and "cond_start" in experiment:
            conditioning_start_frames = [int(experiment["cond_start"])]
        conditioning_frame_count = int(
            experiment.get(
                "conditioning_frame_count",
                experiment.get("cond_frames", len(conditioning_media_paths)),
            )
        )
        conditioning_length = int(experiment.get("conditioning_length", conditioning_frame_count))
        prediction_horizon = int(
            experiment.get(
                "prediction_horizon",
                experiment.get("gt_frames", int(experiment["num_frames"]) - conditioning_length),
            )
        )

        if conditioning_start_frames is None:
            if conditioning_media_paths:
                conditioning_start_frames = list(
                    range(min(conditioning_frame_count, len(conditioning_media_paths)))
                )
                conditioning_media_paths = list(conditioning_media_paths[: len(conditioning_start_frames)])
            else:
                conditioning_start_frames = []

        return BenchmarkCase(
            model_config_path=experiment["model"],
            height=int(experiment["height"]),
            width=int(experiment["width"]),
            num_frames=int(experiment["num_frames"]),
            conditioning_media_paths=conditioning_media_paths,
            conditioning_start_frames=conditioning_start_frames,
            prompt=experiment.get("prompt", default_prompt),
            seed=int(experiment.get("seed", default_seed)),
            gt_video=experiment.get("gt_video", experiment.get("ground_truth_video")),
            compare=bool(experiment.get("compare", default_compare)),
            compare_with_difference=bool(
                experiment.get("compare_with_difference", default_compare_with_difference)
            ),
            input_media_path=experiment.get("input_media_path"),
            conditioning_frame_count=conditioning_frame_count,
            conditioning_length=conditioning_length,
            prediction_horizon=prediction_horizon,
            metadata={
                "clip_id": experiment.get("clip_id"),
                "clip_resolution": experiment.get("clip_resolution"),
                "experiment": experiment,
            },
        )

    def _configure_output_manager(self, global_config: dict[str, Any]) -> None:
        output_root = global_config.get("output_root")
        if not output_root:
            return

        base_results_dir = ensure_dir(
            (resolve_repo_path(output_root) or Path(output_root)) / self.session_timestamp
        )
        base_logs_dir = ensure_dir(repo_root() / "logs" / self.session_timestamp)
        self.output_manager = OutputManager(
            base_results_dir=base_results_dir,
            base_logs_dir=base_logs_dir,
            session_timestamp=self.session_timestamp,
        )

    def _artifacts_for_case(self, case: BenchmarkCase) -> RunArtifacts:
        """Compute the expected artifact locations for a case."""
        return self.output_manager.create_run_artifacts(
            BenchmarkRunner.model_run_key_for_case(case),
            BenchmarkRunner.clip_id_for_case(case),
        )

    def _build_run_subprocess_cmd(self, case: BenchmarkCase, experiment: dict[str, Any]) -> list[str]:
        """Build the subprocess command that reuses the single-run CLI."""
        cmd = [
            sys.executable,
            "-m",
            "src.cli.main",
            "run",
            "--model",
            str(case.model_config_path),
            "--height",
            str(case.height),
            "--width",
            str(case.width),
            "--frames",
            str(case.num_frames),
            "--prompt",
            case.prompt,
            "--seed",
            str(case.seed),
            "--session-timestamp",
            self.session_timestamp,
            "--base-results-dir",
            str(self.output_manager.base_results_dir),
            "--base-logs-dir",
            str(self.output_manager.base_logs_dir),
            "--experiment-id",
            str(experiment.get("experiment_id", "")),
            "--clip-id",
            str(experiment.get("clip_id", "")),
        ]
        if experiment.get("clip_resolution"):
            cmd.extend(["--clip-resolution", str(experiment["clip_resolution"])])
        for cond_input in case.conditioning_media_paths:
            cmd.extend(["--cond-input", str(cond_input)])
        for cond_start in case.conditioning_start_frames:
            cmd.extend(["--cond-start", str(cond_start)])
        if case.input_media_path:
            cmd.extend(["--input-media", str(case.input_media_path)])
        if case.conditioning_frame_count is not None:
            cmd.extend(["--conditioning-frame-count", str(case.conditioning_frame_count)])
        if case.conditioning_length is not None:
            cmd.extend(["--conditioning-length", str(case.conditioning_length)])
        if case.prediction_horizon is not None:
            cmd.extend(["--prediction-horizon", str(case.prediction_horizon)])
        if case.gt_video:
            cmd.extend(["--gt-video", str(case.gt_video)])
        if case.compare:
            cmd.append("--compare")
        if case.compare_with_difference:
            cmd.append("--compare-with-difference")
        if case.output_dir:
            cmd.extend(["--output-dir", str(case.output_dir)])
        return cmd

    def _load_child_result(
        self,
        *,
        artifacts: RunArtifacts,
        experiment: dict[str, Any],
        completed: subprocess.CompletedProcess[str],
    ) -> dict[str, Any]:
        """Load a child result.json or synthesize a failure payload."""
        if artifacts.result_json.exists():
            child_result = json.loads(artifacts.result_json.read_text(encoding="utf-8"))
        else:
            child_result = self._parse_child_stdout_json(completed.stdout) or self._synthesize_subprocess_failure_result(
                artifacts=artifacts,
                experiment=experiment,
                completed=completed,
            )

        child_result["subprocess_returncode"] = completed.returncode
        child_result["subprocess_stdout"] = completed.stdout.strip()
        child_result["subprocess_stderr"] = completed.stderr.strip()
        if completed.returncode != 0 and child_result.get("status") == "success":
            child_result["status"] = "failed"
            child_result["error"] = (
                child_result.get("error")
                or f"Subprocess exited with return code {completed.returncode}"
            )
        if not artifacts.result_json.exists():
            write_json(artifacts.result_json, child_result)
        return child_result

    def _parse_child_stdout_json(self, stdout: str) -> Optional[dict[str, Any]]:
        """Parse the child JSON payload from stdout when available."""
        stripped = stdout.strip()
        if not stripped:
            return None
        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError:
            return None
        return payload if isinstance(payload, dict) else None

    def _synthesize_subprocess_failure_result(
        self,
        *,
        artifacts: RunArtifacts,
        experiment: dict[str, Any],
        completed: subprocess.CompletedProcess[str],
    ) -> dict[str, Any]:
        """Create a failure result when the child process does not produce result.json."""
        return {
            "status": "failed",
            "experiment_id": experiment.get("experiment_id"),
            "clip_id": experiment.get("clip_id"),
            "clip_resolution": experiment.get("clip_resolution"),
            "model_run_key": artifacts.model_run_key,
            "model": str(experiment.get("model")),
            "resolution": [int(experiment.get("height")), int(experiment.get("width"))],
            "num_frames": int(experiment.get("num_frames")),
            "conditioning_media_paths": [str(experiment["conditioning_video"])] if experiment.get("conditioning_video") else [],
            "conditioning_start_frames": [int(experiment.get("cond_start", 0))],
            "conditioning_frame_count": experiment.get("cond_frames"),
            "conditioning_length": experiment.get("conditioning_length", experiment.get("cond_frames")),
            "prediction_horizon": experiment.get("prediction_horizon", experiment.get("gt_frames")),
            "prompt": experiment.get("prompt", ""),
            "seed": int(experiment.get("seed", 171198)),
            "total_time_sec": None,
            "time_per_frame_ms": None,
            "fps_equivalent": None,
            "max_vram_gb": None,
            "output_video": None,
            "log_file": str(artifacts.log_file),
            "result_json": str(artifacts.result_json),
            "run_dir": str(artifacts.run_dir),
            "error": completed.stderr.strip() or completed.stdout.strip() or f"Subprocess exited with return code {completed.returncode}",
            "experiment": experiment,
        }

    def _post_subprocess_cleanup(self) -> None:
        """Run best-effort parent-side cleanup between child experiments."""
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            try:
                torch.cuda.ipc_collect()
            except RuntimeError as exc:
                self.logger.warning("torch.cuda.ipc_collect() failed during sweep cleanup: %s", exc)

    def _write_summary(self, results: list[dict[str, Any]]) -> dict[str, Any]:
        results_dir = ensure_dir(self.output_manager.base_results_dir)
        csv_path = results_dir / "summary.csv"
        json_path = results_dir / "summary.json"

        self._write_csv(csv_path, results)
        summary = {
            "timestamp": self.session_timestamp,
            "total_runs": len(results),
            "successful_runs": sum(result.get("status") == "success" for result in results),
            "failed_runs": sum(result.get("status") != "success" for result in results),
            "results": results,
            "csv_path": str(csv_path),
            "json_path": str(json_path),
        }
        write_json(json_path, summary)
        self.logger.info(
            "Sweep complete: %s",
            asdict(
                SweepRunSummary(
                    timestamp=self.session_timestamp,
                    total_runs=summary["total_runs"],
                    successful_runs=summary["successful_runs"],
                    failed_runs=summary["failed_runs"],
                    csv_path=str(csv_path),
                    json_path=str(json_path),
                )
            ),
        )
        return summary

    def _write_csv(self, path: Path, results: list[dict[str, Any]]) -> None:
        if not results:
            with path.open("w", newline="", encoding="utf-8") as handle:
                handle.write("")
            return

        fieldnames = sorted({key for result in results for key in result.keys()})
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for result in results:
                writer.writerow(
                    {
                        key: result.get(key)
                        if not isinstance(result.get(key), (dict, list))
                        else str(result.get(key))
                        for key in fieldnames
                    }
                )
