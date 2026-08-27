"""Shared utility helpers for benchmark orchestration."""

from __future__ import annotations

import json
import logging
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Optional

import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]


def repo_root() -> Path:
    """Return the repository root."""
    return REPO_ROOT


def now_timestamp() -> str:
    """Return a sortable timestamp string."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def ensure_dir(path: Path) -> Path:
    """Create a directory if it does not yet exist."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def resolve_repo_path(path_like: Optional[str | Path]) -> Optional[Path]:
    """Resolve a path relative to the repository root when needed.

    Environment variables such as ``${GENPD_DATA_ROOT}`` are expanded so public
    manifests can describe external data without hardcoded machine paths.
    """
    if path_like is None:
        return None
    path = Path(os.path.expandvars(str(path_like))).expanduser()
    if path.is_absolute():
        return path
    return (repo_root() / path).resolve()


def slugify(value: str, max_length: int = 80) -> str:
    """Convert free-form text into a filesystem-friendly slug."""
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", value.strip()).strip("-").lower()
    return slug[:max_length] or "run"


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write a JSON file with stable formatting."""
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True))


def read_yaml(path: Path) -> Any:
    """Load YAML content from disk."""
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def find_existing_path(candidates: Iterable[str | Path]) -> Optional[Path]:
    """Return the first existing candidate path."""
    for candidate in candidates:
        resolved = resolve_repo_path(candidate)
        if resolved and resolved.exists():
            return resolved
    return None


def setup_logger(name: str, log_path: Optional[Path] = None) -> logging.Logger:
    """Configure a logger with console and optional file handlers."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    if not any(isinstance(handler, logging.StreamHandler) and not isinstance(handler, logging.FileHandler) for handler in logger.handlers):
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    if log_path is not None:
        ensure_dir(log_path.parent)
        resolved = str(log_path.resolve())
        if not any(isinstance(handler, logging.FileHandler) and handler.baseFilename == resolved for handler in logger.handlers):
            file_handler = logging.FileHandler(log_path)
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)

    return logger
