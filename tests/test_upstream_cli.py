"""Tests for the upstream CLI wrappers: comfyui-free Atomic CLI and the multi-upstream benchmark script."""

from __future__ import annotations

import contextlib
import io
import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import bench_upstreams  # noqa: E402
import cli_atomic  # noqa: E402
import cli_feihou  # noqa: E402
import cli_mamad  # noqa: E402
import cli_mamad  # noqa: E402
import cli_feihou  # noqa: E402
import cli_mamad  # noqa: E402
import cli_mamad  # noqa: E402


def _markers(path: Path) -> dict[str, str]:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        base = 8 + n
        out = {}
        for key, meta in header.items():
            if key == "__metadata__" or not key.endswith(".comfy_quant"):
                continue
            lo, hi = meta["data_offsets"]
            f.seek(base + lo)
            out[key.removesuffix(".comfy_quant")] = f.read(hi - lo).rstrip(b"\x00").decode("utf-8", "replace")
        return out


class AtomicCliSurfaceTests(unittest.TestCase):
    def test_help_lists_core_options(self):
        r = subprocess.run(
            [sys.executable, str(ROOT / "cli_atomic.py"), "--help"],
            capture_output=True, text=True,
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        for opt in ("--prompt", "--image", "--width", "--height", "--seconds", "--steps",
                    "--seed", "--sampler", "--attention-backend", "--vram-gb", "--ram-gb",
                    "--output", "--report-json"):
            self.assertIn(opt, r.stdout)

    def test_parser_defaults_match_benchmark_settings(self):
        a = cli_atomic.build_parser().parse_args(["--prompt", "x", "--output", "o.mp4"])
        self.assertEqual((a.width, a.height, a.fps, a.seconds, a.steps, a.seed), (640, 352, 12.5, 1.0, 2, 42))
        self.assertEqual((a.sampler, a.scheduler, a.attention_backend), ("euler", "magi2_shifted", "Default"))
        self.assertEqual((a.vram_gb, a.ram_gb, a.experts_per_batch, a.token_chunk), (28.0, 150.0, 128, 1024))
        self.assertIsNone(a.image)
        self.assertIsNone(a.report_json)

    def test_default_asset_paths_and_upstreams_exist(self):
        self.assertTrue(cli_atomic.ATOMIC_ROOT.is_dir())
        for key, path in cli_atomic.DEFAULTS.items():
            self.assertTrue(Path(path).exists(), f"{key} default path missing: {path}")

    def test_local_weights_formats_explain_blocked_projects(self):
        # The local main checkpoint mixes dense asym_w4a8_int8 with qtip_tcq_2bit experts.
        markers = _markers(cli_atomic.DEFAULTS["main_model"])
        formats = set()
        for raw in markers.values():
            try:
                formats.add(json.loads(raw).get("format"))
            except Exception:
                pass
        self.assertIn("qtip_tcq_2bit", formats)
        self.assertIn("asym_w4a8_int8", formats)
        # Qwen is int8_tensorwise + ConvRot; the Atomic CLI shim handles exactly that combination.
        qmarkers = _markers(cli_atomic.DEFAULTS["qwen"])
        sample = json.loads(next(iter(qmarkers.values())))
        self.assertEqual(sample.get("format"), "int8_tensorwise")
        self.assertTrue(sample.get("convrot"))
        self.assertIn("int8_tensorwise", (cli_atomic.ATOMIC_ROOT / "backend" / "qwen_w4a8.py").read_text(encoding="utf-8"))
        self.assertIn("qtip_tcq_2bit", (cli_atomic.ATOMIC_ROOT / "backend" / "w4a8_ops.py").read_text(encoding="utf-8"))
        # Wrapper's format list has no QTIP-TCQ reader, which is why it is reported as blocked.
        wrapper_weights = (ROOT / "ComfyUI" / "custom_nodes" / "ComfyUI-MAGI2Wrapper" / "backend" / "weights.py").read_text(encoding="utf-8")
        self.assertNotIn("qtip_tcq_2bit", wrapper_weights)
        self.assertIn("qtip_tcq_2bit", bench_upstreams.BLOCKED["wrapper"])


class BenchScriptTests(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory(dir=str(Path(__file__).resolve().parent))
        self.tmp = Path(self._td.name)

    def tearDown(self):
        self._td.cleanup()

    def _report(self, name: str, payload: dict) -> Path:
        p = self.tmp / f"{name}_report.json"
        p.write_text(json.dumps(payload), encoding="utf-8")
        return p

    def test_extract_normalizes_both_report_schemas(self):
        al = self._report("a", {
            "project": "MAGI-2-ComfyUI",
            "timings_sec": {"text_encode": 26.8, "first_frame": 2.0, "denoise": 107.0,
                            "decode": 11.1, "mux": 0.4, "total": 151.8},
            "peak_vram_gib": 29.27, "attention_backend": "Mamad Attention",
            "width": 640, "height": 352, "fps": 12.5, "seconds": 1.0, "steps": 2, "seed": 42,
        })
        at = self._report("b", {
            "project": "ComfyUI-MAGI2-Atomic",
            "timings_sec": {"text_sec": 25.4, "first_frame_sec": 2.2, "denoise_sec": 133.8,
                            "decode_sec": 12.3, "total_sec": 174.1},
            "peak_vram_gib": 32.36, "attention_backend": "Default",
            "width": 640, "height": 352, "fps": 12.5, "seconds": 1.0, "steps": 2, "seed": 42,
        })
        a = bench_upstreams._extract(al)
        b = bench_upstreams._extract(at)
        self.assertEqual(a["project"], "MAGI-2-ComfyUI")
        self.assertEqual(a["timings_sec"], {"text": 26.8, "first_frame": 2.0, "denoise": 107.0,
                                            "decode": 11.1, "mux": 0.4, "total": 151.8})
        self.assertEqual(b["project"], "ComfyUI-MAGI2-Atomic")
        self.assertEqual(b["timings_sec"], {"text": 25.4, "first_frame": 2.2, "denoise": 133.8,
                                            "decode": 12.3, "mux": 0.0, "total": 174.1})
        self.assertEqual(b["settings"]["steps"], 2)

    def test_compare_only_sorts_fastest_first_and_records_blocked(self):
        r1 = self._report("slow", {
            "project": "ComfyUI-MAGI2-Atomic",
            "timings_sec": {"text_sec": 25.4, "first_frame_sec": 2.2, "denoise_sec": 133.8,
                            "decode_sec": 12.3, "total_sec": 174.1},
            "peak_vram_gib": 32.36,
        })
        r2 = self._report("fast", {
            "project": "MAGI-2-ComfyUI",
            "timings_sec": {"text_encode": 26.8, "first_frame": 2.0, "denoise": 107.0,
                            "decode": 11.1, "mux": 0.4, "total": 151.8},
            "peak_vram_gib": 29.27,
        })
        summary = self.tmp / "summary.json"
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = bench_upstreams.main([
                "--compare-only", "--reports", str(r1), str(r2),
                "--out-dir", str(self.tmp), "--summary", str(summary),
            ])
        self.assertEqual(rc, 0)
        data = json.loads(summary.read_text(encoding="utf-8"))
        self.assertEqual([r["project"] for r in data["results"]], ["MAGI-2-ComfyUI", "ComfyUI-MAGI2-Atomic"])
        self.assertEqual(set(data["blocked"]), {"wrapper", "wf", "hmai"})
        self.assertIn("MAGI-2-ComfyUI", buf.getvalue())
        self.assertIn("174.1", buf.getvalue())

    def test_blocked_project_is_skipped_with_reason(self):
        summary = self.tmp / "summary.json"
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = bench_upstreams.main(["--projects", "wrapper", "--out-dir", str(self.tmp),
                                       "--summary", str(summary)])
        self.assertEqual(rc, 0)
        self.assertIn("[skip] ComfyUI-MAGI2Wrapper", buf.getvalue())
        data = json.loads(summary.read_text(encoding="utf-8"))
        self.assertEqual(data["results"], [])


class FeiHouCliSurfaceTests(unittest.TestCase):
    def test_help_lists_core_options(self):
        r = subprocess.run(
            [sys.executable, str(ROOT / "cli_feihou.py"), "--help"],
            capture_output=True, text=True,
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        for opt in ("--prompt", "--image", "--width", "--height", "--seconds", "--steps",
                    "--seed", "--sampler", "--scheduler", "--tier-mode", "--output", "--report-json"):
            self.assertIn(opt, r.stdout)

    def test_parser_defaults_and_paths(self):
        a = cli_feihou.build_parser().parse_args(["--prompt", "x", "--output", "o.mp4"])
        self.assertEqual((a.width, a.height, a.fps, a.seconds, a.steps, a.seed), (640, 352, 12.5, 1.0, 2, 42))
        self.assertEqual((a.sampler, a.scheduler), ("euler", "simple"))
        self.assertTrue(cli_feihou.FEIHOU_ROOT.is_dir())
        self.assertTrue((cli_feihou.COMFY_ROOT / "comfy").is_dir())
        for key, path in cli_feihou.DEFAULTS.items():
            self.assertTrue(Path(path).exists(), f"{key} default path missing: {path}")
        self.assertEqual(bench_upstreams.PROJECTS["feihou"]["script"], "cli_feihou.py")
        self.assertNotIn("feihou", bench_upstreams.BLOCKED)


class FeiHouCliSurfaceTests(unittest.TestCase):
    def test_help_lists_core_options(self):
        r = subprocess.run(
            [sys.executable, str(ROOT / "cli_feihou.py"), "--help"],
            capture_output=True, text=True,
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        for opt in ("--prompt", "--image", "--width", "--height", "--seconds", "--steps",
                    "--seed", "--sampler", "--scheduler", "--tier-mode", "--output", "--report-json"):
            self.assertIn(opt, r.stdout)

    def test_parser_defaults_and_paths(self):
        a = cli_feihou.build_parser().parse_args(["--prompt", "x", "--output", "o.mp4"])
        self.assertEqual((a.width, a.height, a.fps, a.seconds, a.steps, a.seed), (640, 352, 12.5, 1.0, 2, 42))
        self.assertEqual((a.sampler, a.scheduler), ("euler", "simple"))
        self.assertTrue(cli_feihou.FEIHOU_ROOT.is_dir())
        self.assertTrue((cli_feihou.COMFY_ROOT / "comfy").is_dir())
        for key, path in cli_feihou.DEFAULTS.items():
            self.assertTrue(Path(path).exists(), f"{key} default path missing: {path}")
        self.assertEqual(bench_upstreams.PROJECTS["feihou"]["script"], "cli_feihou.py")
        self.assertNotIn("feihou", bench_upstreams.BLOCKED)


class MamadCliSurfaceTests(unittest.TestCase):
    def test_help_lists_core_options(self):
        r = subprocess.run(
            [sys.executable, str(ROOT / "cli_mamad.py"), "--help"],
            capture_output=True, text=True,
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        for opt in ("--prompt", "--image", "--width", "--height", "--seconds", "--steps",
                    "--seed", "--quality", "--bits", "--ram-gb", "--output", "--report-json"):
            self.assertIn(opt, r.stdout)

    def test_parser_defaults_paths_and_bench_registration(self):
        a = cli_mamad.build_parser().parse_args(["--prompt", "x", "--output", "o.mp4"])
        self.assertEqual((a.width, a.height, a.fps, a.seconds, a.steps, a.seed), (640, 352, 12.5, 1.0, 2, 42))
        self.assertEqual((a.quality, a.bits, a.ram_gb, a.trunk_layers), ("balanced", "auto", 0, -1))
        self.assertTrue(cli_mamad.MAMAD_ROOT.is_dir())
        self.assertTrue((cli_mamad.COMFY_ROOT / "comfy").is_dir())
        for key, path in cli_mamad.DEFAULTS.items():
            self.assertTrue(Path(path).exists(), f"{key} default path missing: {path}")
        self.assertEqual(bench_upstreams.PROJECTS["mamad"]["script"], "cli_mamad.py")
        self.assertNotIn("mamad", bench_upstreams.BLOCKED)


class MamadCliSurfaceTests(unittest.TestCase):
    def test_help_lists_core_options(self):
        r = subprocess.run(
            [sys.executable, str(ROOT / "cli_mamad.py"), "--help"],
            capture_output=True, text=True,
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        for opt in ("--prompt", "--image", "--width", "--height", "--seconds", "--steps",
                    "--seed", "--quality", "--bits", "--ram-gb", "--output", "--report-json"):
            self.assertIn(opt, r.stdout)

    def test_parser_defaults_paths_and_bench_registration(self):
        a = cli_mamad.build_parser().parse_args(["--prompt", "x", "--output", "o.mp4"])
        self.assertEqual((a.width, a.height, a.fps, a.seconds, a.steps, a.seed), (640, 352, 12.5, 1.0, 2, 42))
        self.assertEqual((a.quality, a.bits, a.ram_gb, a.trunk_layers), ("balanced", "auto", 0, -1))
        self.assertTrue(cli_mamad.MAMAD_ROOT.is_dir())
        self.assertTrue((cli_mamad.COMFY_ROOT / "comfy").is_dir())
        for key, path in cli_mamad.DEFAULTS.items():
            self.assertTrue(Path(path).exists(), f"{key} default path missing: {path}")
        self.assertEqual(bench_upstreams.PROJECTS["mamad"]["script"], "cli_mamad.py")
        self.assertNotIn("mamad", bench_upstreams.BLOCKED)


if __name__ == "__main__":
    unittest.main()
