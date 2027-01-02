"""The upstream MAGI-2-ComfyUI project must stay byte-identical to the pinned upstream commit."""

from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
UPSTREAM = ROOT / "ComfyUI" / "custom_nodes" / "MAGI-2-ComfyUI"
UPSTREAM_REL = "ComfyUI/custom_nodes/MAGI-2-ComfyUI"
BASELINE = ROOT / "upstream_baseline.json"


class UpstreamPristineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = json.loads(BASELINE.read_text(encoding="utf-8"))
        cls.expected = cls.base["files"]

    def test_every_upstream_file_matches_sha256(self):
        self.assertTrue(UPSTREAM.is_dir(), f"{UPSTREAM_REL}/ upstream project directory is missing")
        actual = sorted(
            p.relative_to(UPSTREAM).as_posix() for p in UPSTREAM.rglob("*")
            if p.is_file() and "__pycache__" not in p.parts and p.suffix not in (".pyc", ".pyo")
        )
        self.assertEqual(actual, sorted(self.expected), f"{UPSTREAM_REL}/ file set differs from upstream")
        for rel, want in self.expected.items():
            got = hashlib.sha256((UPSTREAM / rel).read_bytes()).hexdigest()
            self.assertEqual(got, want, f"upstream file was modified: {rel}")

    def test_baseline_metadata(self):
        self.assertEqual(self.base["upstream_repo"], "alisson-anjos/MAGI-2-ComfyUI")
        self.assertEqual(self.base["upstream_commit"], "ff1651ba0ff699a66b2719bc91eee39fe4ee9bf3")
        self.assertEqual(self.base["root"], UPSTREAM_REL)
        self.assertIn("backend/pipeline.py", self.expected)
        self.assertIn("nodes.py", self.expected)
        self.assertIn("LICENSE", self.expected)
        self.assertGreater(len(self.expected), 150)

    def test_upstream_backend_imports_from_flat_layout(self):
        import cli_alisson as cli

        self.assertEqual(cli.UPSTREAM_DIR, UPSTREAM.resolve())
        import sys

        if str(cli.UPSTREAM_DIR) not in sys.path:
            sys.path.insert(0, str(cli.UPSTREAM_DIR))
        from backend import pipeline, w4a8_ops
        from backend.native import ear_vae, vae2_2

        self.assertTrue(hasattr(pipeline, "sample_latents"))
        self.assertTrue(hasattr(w4a8_ops, "StreamingMagi2Wrapper"))
        self.assertTrue(hasattr(ear_vae, "AudioVAE"))
        self.assertTrue(hasattr(vae2_2, "Wan2_2_VAE"))


if __name__ == "__main__":
    unittest.main()
