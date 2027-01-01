"""The speed measurement and the time estimate of the Hardware Advisor. Needs no card and no model."""

from __future__ import annotations

import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend import advisor, speed, times  # noqa: E402

PC = {"disk_gb_s": 4.5, "card_tflops": 239.0}
HW = {"gpu_name": "RTX 5090", "vram_gb": 31.8, "ram_total_gb": 78.0, "ram_avail_gb": 74.0, "disk_free_gb": 500.0,
      "installed_models": ["qtip_2bit_sharded"], "installed_loras": ["dmd2"]}


def estimate(w, h, s, fps=12.5, steps=6, attention="Default", ram=46.0, pc=PC):
    return speed.estimate(w, h, s, fps, steps, attention, "qtip_2bit_sharded", 128.0, 30.0, ram, pc)


class Speed(unittest.TestCase):
    def setUp(self):
        for patch in (mock.patch.object(times, "_load", lambda: self.rows), mock.patch.object(speed, "saved", lambda: PC)):
            patch.start()
            self.addCleanup(patch.stop)
        self.rows = []

    def test_near_the_measured_steps(self):
        # RTX 5090 and 80 GB RAM: warm steps in seconds, from docs/BENCHMARKS.md and later runs
        for w, h, s, fps, attention, took in (
            (640, 352, 5, 12.5, "Default", 26), (640, 352, 5, 25, "Default", 36), (896, 512, 5, 25, "Default", 63),
            (640, 352, 15, 12.5, "SageAttention", 41), (896, 512, 15, 12.5, "SageAttention", 72),
        ):
            got = estimate(w, h, s, fps, attention=attention)["step"]
            self.assertLess(abs(got / took - 1), 0.25, (w, h, s, fps, got, took))

    def test_what_makes_it_slower(self):
        base = estimate(640, 352, 5)["seconds"]
        self.assertGreater(estimate(1280, 720, 5)["seconds"], base)
        self.assertGreater(estimate(640, 352, 5, ram=0.0)["seconds"], base)
        self.assertGreater(estimate(640, 352, 5, pc={**PC, "disk_gb_s": 1.0})["seconds"], base)
        self.assertGreater(estimate(640, 352, 5, pc={**PC, "card_tflops": 120.0})["seconds"], base)

    def test_runs_on_this_pc_correct_it(self):
        plain = estimate(640, 352, 5)
        row = {"model": "qtip_2bit_sharded", "speed_mode": "Exact", "tokens": plain["tokens"], "batch": 1, "steps": 6}
        self.rows = [{**row, "attention": "Default", "s_per_step": 60.0}]
        self.assertTrue(estimate(640, 352, 5)["from_runs"])
        self.assertAlmostEqual(estimate(640, 352, 5)["seconds"], 6 * 60 + 27, delta=3)
        self.assertFalse(estimate(1280, 720, 5)["from_runs"])  # another size says nothing about this one
        self.rows = [{k: v for k, v in row.items() if k != "steps"} | {"s_per_step": 60.0}]  # written by an older version
        self.assertFalse(estimate(640, 352, 5)["from_runs"])

    def test_not_measured_and_broken_file(self):
        self.assertFalse(estimate(640, 352, 5, pc={})["measured"])
        mock.patch.stopall()
        with tempfile.TemporaryDirectory() as d, mock.patch.object(times, "_file", lambda: Path(d) / "magi2_times.json"):
            self.assertEqual(speed.saved(), {})
            (Path(d) / "magi2_speed.json").write_text("{broken")
            self.assertEqual(speed.saved(), {})

    def test_disk(self):
        with tempfile.TemporaryDirectory() as d:
            data = bytes(20 << 20)
            head = json.dumps({"w": {"dtype": "U8", "shape": [len(data)], "data_offsets": [0, len(data)]}}).encode()
            for i in range(3):
                (Path(d) / f"{i}.safetensors").write_bytes(struct.pack("<Q", len(head)) + head + data)
            self.assertGreater(speed.disk_gb_s(Path(d)), 0)
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(speed.disk_gb_s(Path(d)))

    def test_advisor(self):
        with mock.patch.object(speed, "attentions", lambda: ["Default", "Mamad Attention", "SageAttention"]):
            rec_m = advisor.with_estimate(HW, advisor.recommend_config(HW), 1280, 720, 20.0, 12.5)
            self.assertEqual(rec_m["attention_backend"], "Mamad Attention")
        with mock.patch.object(speed, "attentions", lambda: ["Default", "SageAttention"]):
            rec = advisor.with_estimate(HW, advisor.recommend_config(HW), 1280, 720, 20.0, 12.5)
            self.assertEqual(rec["attention_backend"], "SageAttention")
            self.assertIn("Video: 1280x720, 20 s", rec["summary_text"])
            self.assertIn("Sampler: 1280x720", rec["summary_text"])
            short = advisor.with_estimate(HW, advisor.recommend_config(HW))
            self.assertEqual((short["width"], short["height"], short["video_seconds"], short["attention_backend"]), (896, 512, 5.0, "Default"))
            slow = advisor.with_estimate({**HW, "vram_gb": 8.0}, advisor.recommend_config({**HW, "vram_gb": 8.0}), 1280, 720, 30.0, 25.0)
            self.assertTrue(any("fit" in w for w in slow["warnings"]))
            six, sixteen = (advisor.with_estimate(HW, advisor.recommend_config(HW), steps=n) for n in (0, 16))
            self.assertIn("16 steps", sixteen["summary_text"])
            self.assertGreater(sixteen["estimate"]["seconds"], 1.5 * six["estimate"]["seconds"])

    @unittest.skipIf(os.name == "nt", "measured on Linux")
    def test_entropack_reads_while_it_computes(self):
        for ram, took in ((87.0, 23.1), (63.0, 23.3), (33.0, 23.6)):  # GB of RAM for the model, 896x512, 5 s
            got = speed.estimate(896, 512, 5, 12.5, 8, "Default", "entropack_mix_128", 128.0, 30.0, ram, {"disk_gb_s": 4.8, "card_tflops": 239.0})["step"]
            self.assertLess(abs(got / took - 1), 0.1, (ram, got, took))


if __name__ == "__main__":
    unittest.main()
