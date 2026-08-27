"""Command line interface for single runs and full sweeps."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

from src.benchmark.model_factory import wrapper_from_model_config
from src.benchmark.utils import now_timestamp


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI parser."""
    parser = argparse.ArgumentParser(description="Benchmark LTX-Video for predictive display research.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Run a single benchmark case.")
    run_parser.add_argument("--model", required=True, help="Pipeline config YAML path.")
    run_parser.add_argument("--height", required=True, type=int, help="Output frame height.")
    run_parser.add_argument("--width", required=True, type=int, help="Output frame width.")
    run_parser.add_argument("--frames", required=True, type=int, help="Number of frames to generate.")
    run_parser.add_argument("--cond-input", action="append", default=[], help="Conditioning media path. Repeat for multiple inputs.")
    run_parser.add_argument("--cond-start", action="append", type=int, default=[], help="Conditioning start frame. Repeat to match --cond-input.")
    run_parser.add_argument("--prompt", default="", help="Optional text prompt.")
    run_parser.add_argument("--seed", type=int, default=171198, help="Random seed.")
    run_parser.add_argument("--output-dir", default=None, help="Optional output directory override.")
    run_parser.add_argument("--input-media", default=None, help="Optional input media path for image-to-video or video extension workflows.")
    run_parser.add_argument(
        "--conditioning-frame-count",
        type=int,
        default=None,
        help="Explicit number of conditioning frames represented by the conditioning input.",
    )
    run_parser.add_argument(
        "--conditioning-length",
        type=int,
        default=None,
        help="Rollout protocol conditioning length. Defaults to --conditioning-frame-count or 9.",
    )
    run_parser.add_argument(
        "--prediction-horizon",
        type=int,
        default=None,
        help="Rollout protocol prediction horizon. Defaults to frames - conditioning length.",
    )
    run_parser.add_argument("--gt-video", default=None, help="Optional ground-truth video for comparison.")
    run_parser.add_argument("--compare", action="store_true", help="Run comparison helper scripts when GT is provided.")
    run_parser.add_argument("--compare-with-difference", action="store_true", help="Also run the difference-view comparison helper.")
    run_parser.add_argument("--session-timestamp", default=None, help="Optional shared session timestamp for sweep subprocess runs.")
    run_parser.add_argument("--base-results-dir", default=None, help="Optional base results directory override.")
    run_parser.add_argument("--base-logs-dir", default=None, help="Optional base logs directory override.")
    run_parser.add_argument("--experiment-id", default=None, help="Optional experiment identifier metadata.")
    run_parser.add_argument("--clip-id", default=None, help="Optional clip identifier metadata.")
    run_parser.add_argument("--clip-resolution", default=None, help="Optional clip resolution metadata.")

    sweep_parser = subparsers.add_parser("sweep", help="Run a full benchmark sweep.")
    sweep_parser.add_argument("--config", default="manifests/generated/experiment_matrix_ltx.yaml", help="Experiment matrix YAML.")
    sweep_parser.add_argument("--cond-input", action="append", default=[], help="Default conditioning media path. Repeat for multiple inputs.")
    sweep_parser.add_argument("--cond-start", action="append", type=int, default=[], help="Default conditioning start frame. Repeat to match --cond-input.")
    sweep_parser.add_argument("--prompt", default="", help="Default prompt override.")

    clip_bank_parser = subparsers.add_parser("build-clip-bank", help="Build clip-bank assets and clip manifests.")
    clip_bank_parser.add_argument("--config", default="manifests/clips/clip_sources.yaml", help="Clip source YAML.")
    clip_bank_parser.add_argument("--clip-bank-root", default="clip_bank", help="Destination root for clip assets.")
    clip_bank_parser.add_argument("--manifests-root", default="manifests/clips", help="Destination root for manifest files.")

    matrix_parser = subparsers.add_parser("build-matrix", help="Build an experiment matrix from the clip manifest.")
    matrix_parser.add_argument("--config", default="manifests/matrices/base_matrix.yaml", help="Matrix builder YAML.")
    matrix_parser.add_argument("--clip-manifest", default="manifests/clips/clip_manifest.csv", help="Input clip manifest CSV.")
    matrix_parser.add_argument("--manifests-root", default="manifests/generated", help="Destination root for matrix outputs.")

    return parser


def main(argv: Optional[list[str]] = None) -> None:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)
    timestamp = now_timestamp()

    if args.command == "run":
        from src.benchmark.output_manager import OutputManager
        from src.benchmark.runner import BenchmarkCase, BenchmarkRunner

        output_manager = OutputManager(
            base_results_dir=Path(args.base_results_dir) if args.base_results_dir else None,
            base_logs_dir=Path(args.base_logs_dir) if args.base_logs_dir else None,
            session_timestamp=args.session_timestamp or timestamp,
        )
        runner = BenchmarkRunner(output_manager, inference_wrapper=wrapper_from_model_config(args.model))
        case = BenchmarkCase(
            model_config_path=args.model,
            height=args.height,
            width=args.width,
            num_frames=args.frames,
            conditioning_media_paths=args.cond_input,
            conditioning_start_frames=args.cond_start,
            prompt=args.prompt,
            seed=args.seed,
            output_dir=args.output_dir,
            gt_video=args.gt_video,
            compare=args.compare,
            compare_with_difference=args.compare_with_difference,
            input_media_path=args.input_media,
            conditioning_frame_count=args.conditioning_frame_count,
            conditioning_length=args.conditioning_length,
            prediction_horizon=args.prediction_horizon,
            metadata={
                "clip_id": args.clip_id,
                "clip_resolution": args.clip_resolution,
                "experiment": {
                    "experiment_id": args.experiment_id,
                    "clip_id": args.clip_id,
                    "clip_resolution": args.clip_resolution,
                    "conditioning_length": args.conditioning_length,
                    "prediction_horizon": args.prediction_horizon,
                },
            },
        )
        result = runner.run_case(case)
        print(json.dumps(result, indent=2, sort_keys=True))
        return

    if args.command == "sweep":
        from src.experiments.experiment_runner import ExperimentRunner

        summary = ExperimentRunner(session_timestamp=timestamp).run(
            config_path=Path(args.config),
            conditioning_media_paths=args.cond_input,
            conditioning_start_frames=args.cond_start,
            prompt=args.prompt,
        )
        print(json.dumps(summary, indent=2, sort_keys=True))
        return

    if args.command == "build-clip-bank":
        from src.data.clip_bank_builder import build_clip_bank

        summary = build_clip_bank(
            args.config,
            clip_bank_root=args.clip_bank_root,
            manifests_root=args.manifests_root,
        )
        print(json.dumps(summary, indent=2, sort_keys=True))
        return

    if args.command == "build-matrix":
        from src.data.experiment_matrix_builder import build_experiment_matrix

        summary = build_experiment_matrix(
            args.config,
            clip_manifest_path=args.clip_manifest,
            manifests_root=args.manifests_root,
        )
        print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
