"""Lightweight CPU-only release checks."""

from __future__ import annotations

import csv
import os
import unittest
from pathlib import Path

import yaml

from src.benchmark.model_factory import wrapper_from_model_config
from src.benchmark.utils import resolve_repo_path


REPO_ROOT = Path(__file__).resolve().parents[1]
TEXT_SUFFIXES = {".py", ".md", ".yaml", ".yml", ".csv", ".json", ".txt"}


class ReleaseStructureTests(unittest.TestCase):
    def test_no_private_absolute_paths_or_sensitive_filenames(self) -> None:
        forbidden_text = [
            "/" + "home" + "/" + "aws" + "/",
            "/" + "Users" + "/",
            "svd" + "_hf" + "_token",
            "HUGGINGFACE" + "_TOKEN",
            "BEGIN " + "PRIVATE KEY",
            "BEGIN " + "RSA PRIVATE KEY",
        ]
        for path in REPO_ROOT.rglob("*"):
            if path.is_dir() or any(part in {".git", "__pycache__"} for part in path.parts):
                continue
            lowered_name = path.name.lower()
            self.assertNotIn("token", lowered_name, path)
            if path.suffix not in TEXT_SUFFIXES:
                continue
            text = path.read_text(encoding="utf-8")
            for needle in forbidden_text:
                self.assertNotIn(needle, text, path)

    def test_source_root_environment_expansion(self) -> None:
        old_value = os.environ.get("GENPD_DATA_ROOT")
        os.environ["GENPD_DATA_ROOT"] = "/tmp/genpd_data"
        try:
            resolved = resolve_repo_path("${GENPD_DATA_ROOT}/Town01/0000/image")
        finally:
            if old_value is None:
                os.environ.pop("GENPD_DATA_ROOT", None)
            else:
                os.environ["GENPD_DATA_ROOT"] = old_value
        self.assertEqual(str(resolved), "/tmp/genpd_data/Town01/0000/image")

    def test_manifest_counts(self) -> None:
        n5_rows = list(csv.DictReader((REPO_ROOT / "manifests/clips/clip_manifest.csv").open()))
        n30_rows = list(csv.DictReader((REPO_ROOT / "manifests/clips/vtc_n30/clip_manifest.csv").open()))
        self.assertEqual(len(n5_rows), 10)
        self.assertEqual(len({row["clip_id"] for row in n5_rows}), 10)
        self.assertEqual(len(n30_rows), 30)
        self.assertEqual(len({row["clip_id"] for row in n30_rows}), 30)

    def test_frozen_matrix_counts(self) -> None:
        expected = {
            "experiment_matrix_ltx.yaml": 10,
            "experiment_matrix_ltx_13b.yaml": 10,
            "experiment_matrix_svd.yaml": 10,
            "experiment_matrix_wan.yaml": 20,
            "vtc_n30/experiment_matrix_vtc_n30_512_ltx2b.yaml": 30,
        }
        for rel_path, count in expected.items():
            payload = yaml.safe_load((REPO_ROOT / "manifests/generated" / rel_path).read_text())
            self.assertEqual(len(payload["experiments"]), count, rel_path)

    def test_model_factory_dispatch_without_loading_checkpoints(self) -> None:
        svd = wrapper_from_model_config(REPO_ROOT / "configs/models/svd/svd-1.1.yaml")
        wan_i2v = wrapper_from_model_config(REPO_ROOT / "configs/models/wan/wan-i2v.yaml")
        wan_vace = wrapper_from_model_config(REPO_ROOT / "configs/models/wan/wan-vace-1.3b.yaml")
        self.assertEqual(type(svd).__name__, "SVDInferenceWrapper")
        self.assertEqual(type(wan_i2v).__name__, "WanI2VInferenceWrapper")
        self.assertEqual(type(wan_vace).__name__, "WanVACEInferenceWrapper")


if __name__ == "__main__":
    unittest.main()
