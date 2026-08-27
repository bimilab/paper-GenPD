#!/usr/bin/env python3
"""Summarize every benchmark timestamp directory under a results root."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from summarize_results import DEFAULT_MAX_STEPS, summarize_results


TIMESTAMP_PATTERN = re.compile(r"^\d{8}_\d{6}$")
DEFAULT_INDEX_PATH = Path("outputs") / "tables" / "all_summaries_index.csv"


@dataclass(frozen=True)
class FolderStatus:
    """Status for one immediate results subdirectory."""

    path: Path
    status: str
    result_json_count: int
    summary_exists: bool
    successful_runs: Optional[int] = None
    error: Optional[str] = None


def _is_timestamp_folder(path: Path) -> bool:
    """Return true for timestamp-like results folders."""
    return path.is_dir() and bool(TIMESTAMP_PATTERN.match(path.name))


def _result_json_count(path: Path) -> int:
    """Count benchmark result JSON files below a folder."""
    return sum(1 for result_path in path.rglob("result.json") if result_path.is_file())


def _successful_runs_from_summary_json(path: Path) -> Optional[int]:
    """Read successful run count from summary.json when available."""
    summary_json = path / "summary.json"
    if not summary_json.exists():
        return None
    try:
        payload = json.loads(summary_json.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    value = payload.get("successful_runs")
    return int(value) if value is not None else None


def _write_index(path: Path, statuses: list[FolderStatus]) -> None:
    """Write a compact CSV index of all scanned timestamp folders."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "timestamp_path",
        "status",
        "summary_exists",
        "result_json_files",
        "successful_runs",
        "error",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for item in statuses:
            writer.writerow(
                {
                    "timestamp_path": str(item.path),
                    "status": item.status,
                    "summary_exists": item.summary_exists,
                    "result_json_files": item.result_json_count,
                    "successful_runs": item.successful_runs if item.successful_runs is not None else "",
                    "error": item.error or "",
                }
            )


def summarize_all_results(
    results_root: str | Path,
    *,
    force: bool = False,
    collect: bool = False,
    index_path: str | Path = DEFAULT_INDEX_PATH,
    max_steps: int = DEFAULT_MAX_STEPS,
) -> list[FolderStatus]:
    """Summarize each immediate timestamp results folder."""
    root = Path(results_root).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"Results root not found: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Results root is not a directory: {root}")

    statuses: list[FolderStatus] = []
    folders = sorted(path for path in root.iterdir() if _is_timestamp_folder(path))
    for folder in folders:
        result_count = _result_json_count(folder)
        summary_csv = folder / "summary.csv"
        summary_exists = summary_csv.exists()

        if result_count == 0:
            statuses.append(
                FolderStatus(
                    path=folder,
                    status="skipped_no_results",
                    result_json_count=0,
                    summary_exists=summary_exists,
                    successful_runs=_successful_runs_from_summary_json(folder),
                )
            )
            continue

        if summary_exists and not force:
            statuses.append(
                FolderStatus(
                    path=folder,
                    status="skipped_existing_summary",
                    result_json_count=result_count,
                    summary_exists=True,
                    successful_runs=_successful_runs_from_summary_json(folder),
                )
            )
            continue

        try:
            report = summarize_results(folder, max_steps=max_steps)
            statuses.append(
                FolderStatus(
                    path=folder,
                    status="summarized",
                    result_json_count=result_count,
                    summary_exists=True,
                    successful_runs=int(report.get("successful_runs", 0)),
                )
            )
        except Exception as exc:  # noqa: BLE001
            statuses.append(
                FolderStatus(
                    path=folder,
                    status="failed",
                    result_json_count=result_count,
                    summary_exists=summary_exists,
                    successful_runs=_successful_runs_from_summary_json(folder),
                    error=str(exc),
                )
            )

    if collect:
        _write_index(Path(index_path), statuses)
    return statuses


def _count_statuses(statuses: list[FolderStatus]) -> dict[str, int]:
    """Count high-level report categories."""
    summarized = sum(item.status == "summarized" for item in statuses)
    skipped = sum(item.status.startswith("skipped") for item in statuses)
    failed = sum(item.status == "failed" for item in statuses)
    return {
        "scanned": len(statuses),
        "summarized": summarized,
        "skipped": skipped,
        "failed": failed,
    }


def build_parser() -> argparse.ArgumentParser:
    """Build CLI parser."""
    parser = argparse.ArgumentParser(description="Summarize all benchmark timestamp folders under results/.")
    parser.add_argument("results_root", nargs="?", default="results", help="Top-level results directory.")
    parser.add_argument("--force", action="store_true", help="Regenerate summary.csv even if it already exists.")
    parser.add_argument("--collect", action="store_true", help="Write outputs/tables/all_summaries_index.csv.")
    parser.add_argument("--index-path", default=str(DEFAULT_INDEX_PATH), help="CSV path for --collect output.")
    parser.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS, help="Number of MAD step columns to emit.")
    return parser


def main() -> None:
    """CLI entry point."""
    args = build_parser().parse_args()
    try:
        statuses = summarize_all_results(
            args.results_root,
            force=args.force,
            collect=args.collect,
            index_path=args.index_path,
            max_steps=args.max_steps,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"Failed to scan results: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    counts = _count_statuses(statuses)
    print(f"Results root: {Path(args.results_root).expanduser().resolve()}")
    print(f"Folders scanned: {counts['scanned']}")
    print(f"Summarized: {counts['summarized']}")
    print(f"Skipped: {counts['skipped']}")
    print(f"Failed: {counts['failed']}")
    print()

    for item in statuses:
        message = (
            f"{item.path}: {item.status} "
            f"(result.json={item.result_json_count}, summary={item.summary_exists}"
        )
        if item.successful_runs is not None:
            message += f", success={item.successful_runs}"
        if item.error:
            message += f", error={item.error}"
        message += ")"
        print(message)

    if args.collect:
        print()
        print(f"Wrote index: {Path(args.index_path)}")

    if counts["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
