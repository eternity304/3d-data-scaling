"""Offline checks for research provenance and cluster setup."""

import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class ResearchTests(unittest.TestCase):
    def test_local_links_resolve(self) -> None:
        for document in ROOT.rglob("*.md"):
            if any(part.startswith(".") for part in document.relative_to(ROOT).parts):
                continue
            for target in re.findall(r"\]\(([^)]+)\)", document.read_text(encoding="utf-8")):
                if "://" in target or target.startswith("#"):
                    continue
                with self.subTest(document=document, target=target):
                    self.assertTrue((document.parent / target.split("#")[0]).exists())

    def test_bibliography_covers_review(self) -> None:
        bib = (ROOT / "references/bibliography.bib").read_text(encoding="utf-8")
        review = (ROOT / "research/literature-review.md").read_text(encoding="utf-8")
        keys = re.findall(r"^@\w+\{([^,]+),", bib, flags=re.MULTILINE)
        self.assertTrue(keys)
        self.assertEqual(len(keys), len(set(keys)))
        ids = re.findall(r"eprint = \{([\d.]+)\}", bib)
        self.assertEqual(len(ids), len(set(ids)))
        cited = set(re.findall(r"arxiv\.org/(?:abs|html|pdf)/(\d{4}\.\d{5})", review))
        self.assertTrue(cited.issubset(ids), cited.difference(ids))
        for url in re.findall(r"url = \{([^}]+)\}", bib):
            with self.subTest(url=url):
                self.assertTrue(url in review, f"Missing review link for {url}")


class ClusterEnvironmentTests(unittest.TestCase):
    def test_private_idempotent_setup(self) -> None:
        with tempfile.TemporaryDirectory(prefix="scratch test ") as scratch:
            command = """
                set -eu
                source scripts/cluster-env.sh
                source scripts/cluster-env.sh
                printf '%s\\n' "$HF_TOKEN_PATH" "$HF_HOME" "$HF_HUB_CACHE" \
                    "$HF_ASSETS_CACHE" "$HF_XET_CACHE" "$HF_DATASETS_CACHE" "$TORCH_HOME"
            """
            result = subprocess.run(
                ["bash", "-c", command],
                cwd=ROOT,
                env={"PATH": os.defpath, "SCRATCH": scratch,
                     "HF_TOKEN_PATH": "sentinel", "HF_HOME": "unchanged"},
                check=True,
                capture_output=True,
                text=True,
            )
            token_path, home, *caches = result.stdout.splitlines()
            self.assertEqual((token_path, home), ("sentinel", "unchanged"))
            root = Path(scratch) / "3d-data-scaling"
            self.assertEqual(root.stat().st_mode & 0o077, 0)
            self.assertEqual(len(set(caches)), 5)
            for cache in caches:
                self.assertTrue(Path(cache).is_relative_to(root))
                self.assertTrue(Path(cache).is_dir())

    def test_missing_scratch_fails(self) -> None:
        result = subprocess.run(
            ["bash", "-uc", "source scripts/cluster-env.sh"],
            cwd=ROOT,
            env={"PATH": os.defpath},
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("SCRATCH", result.stderr)
