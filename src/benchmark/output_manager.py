"""Run-folder creation and output persistence helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from .utils import ensure_dir, now_timestamp, repo_root, slugify, write_json


@dataclass
class RunArtifacts:
    """Paths associated with a single benchmark run."""

    run_id: str
    model_run_key: str
    clip_id: str
    run_dir: Path
    output_dir: Path
    comparisons_dir: Path
    result_json: Path
    log_file: Path


class OutputManager:
    """Create run-scoped result and log directories."""

    def __init__(self, base_results_dir: Optional[Path] = None, base_logs_dir: Optional[Path] = None, session_timestamp: Optional[str] = None) -> None:
        self.session_timestamp = session_timestamp or now_timestamp()
        self.base_results_dir = ensure_dir(base_results_dir or (repo_root() / "results" / self.session_timestamp))
        self.base_logs_dir = ensure_dir(base_logs_dir or (repo_root() / "logs" / self.session_timestamp))

    def create_run_artifacts(self, model_run_key: str, clip_id: str) -> RunArtifacts:
        """Create the per-run folder structure."""
        run_id = slugify(f"{model_run_key}__{clip_id}")
        run_dir = ensure_dir(self.base_results_dir / model_run_key / clip_id)
        output_dir = ensure_dir(run_dir / "generated")
        comparisons_dir = ensure_dir(run_dir / "comparisons")
        result_json = run_dir / "result.json"
        log_file = self.base_logs_dir / f"{run_id}.log"
        return RunArtifacts(
            run_id=run_id,
            model_run_key=model_run_key,
            clip_id=clip_id,
            run_dir=run_dir,
            output_dir=output_dir,
            comparisons_dir=comparisons_dir,
            result_json=result_json,
            log_file=log_file,
        )

    def save_result(self, artifacts: RunArtifacts, result: dict[str, Any]) -> Path:
        """Persist a run result as JSON."""
        write_json(artifacts.result_json, result)
        return artifacts.result_json
