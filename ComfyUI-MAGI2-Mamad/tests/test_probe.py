"""Full-size probe without CUDA or model files. python tests/test_probe.py"""
import contextlib
import os
import sys
import unittest
from types import SimpleNamespace as N
from unittest.mock import Mock, patch

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from engine import probe as P


class Probe(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.cuda = Mock()
        self.cuda.device.return_value = contextlib.nullcontext()
        self.cuda.get_device_capability.return_value = (8, 9)
        self.cuda.mem_get_info.return_value = (14e9, 16e9)
        self.cuda.memory_allocated.return_value = 2e9
        self.cuda.max_memory_allocated.return_value = 5e9
        self.cuda.OutOfMemoryError = torch.cuda.OutOfMemoryError
        stack.enter_context(patch.object(torch, "cuda", self.cuda))
        stack.enter_context(patch.object(P.S, "slower", return_value=1))
        self.step = stack.enter_context(patch.object(P, "_step", return_value=8.75))

    def test_preflight(self):
        for sizes in ((0, 1, 2), (1.5, 1, 1), (False, 1, 1), (10,), (P.MAX_TOKENS, 1, 1)):
            self.assertEqual(P.run("cuda", sizes)["status"], "limit")
        self.assertEqual(P.run("cuda", (1, 2, 3), busy=lambda: True)["status"], "busy")
        self.assertEqual(P.run("cuda", (1, 2, 3), cancelled=lambda: True)["status"], "cancelled")
        self.cuda.is_available.assert_not_called()
        self.assertEqual(P.run("cpu", (1, 2, 3))["status"], "unsupported")
        with patch.object(P.S, "slower", return_value=10):
            self.assertEqual(P.run("cuda", (63000, 50, 50))["status"], "limit")
        self.cuda.mem_get_info.return_value = (2e9, 16e9)
        self.assertEqual(P.run("cuda", (1, 2, 3))["status"], "limit")
        self.step.assert_not_called()
        self.cuda.reset_peak_memory_stats.assert_not_called()

    def test_no_truncation_or_cache(self):
        sizes = (65000, 432, 400)
        result = P.run("cuda", sizes)
        self.assertEqual(self.step.call_args.args[1], sizes)
        self.assertEqual((result["status"], result["tokens"], result["seconds"], result["peak_gb"]), ("ok", sum(sizes), 8.75, 3))
        self.assertEqual(result["estimated_s"], round(P.S.gpu_seconds(sum(sizes)), 2))
        self.cuda.empty_cache.assert_called_once()
        self.cuda.mem_get_info.return_value = (1e9, 16e9)
        self.assertEqual(P.run("cuda", sizes)["status"], "limit")
        self.step.assert_called_once()

    def test_clean_up(self):
        for error, status in ((RuntimeError("CUDA driver error 2 in launch"), "oom"), (FileNotFoundError(), "unsupported"),
                              (RuntimeError("private path"), "error")):
            self.step.side_effect = error
            result = P.run("cuda", (1, 2, 3))
            self.assertEqual(result["status"], status)
            self.assertNotIn("private path", result["message"])
            self.assertNotIn("seconds", result)
            self.assertEqual([call[0] for call in self.cuda.mock_calls[-3:]], ["synchronize", "max_memory_allocated", "empty_cache"])

    def test_interrupt(self):
        self.step.side_effect = lambda device, sizes, check: check()
        for flag, status in (("cancelled", "cancelled"), ("busy", "busy")):
            self.assertEqual(P.run("cuda", (1, 2, 3), **{flag: Mock(side_effect=[False, False, True])})["status"], status)
        with patch.object(P.time, "monotonic", side_effect=[0, 1, 2, P.DEADLINE]):
            self.assertEqual(P.run("cuda", (1, 2, 3))["status"], "timeout")
        self.assertEqual(self.cuda.empty_cache.call_count, 3)


class Step(unittest.TestCase):
    def test_all_layers_and_heads(self):
        # Exercise the real Model.step, including input and output adapters.
        m, sizes, layers, heads = P.model, (4, 2, 3), [], []
        layer = lambda gen, moe, mods: N(moe=moe, lora={}, merge=lambda: ())
        bank = dict(data=None, where=None, level=torch.ones(256, dtype=torch.long), side=None)
        mix = lambda s, *args, **kw: (s[:, :16], None, None)
        route = lambda *args: ([None] * P.HEADS,) * 3
        kernels = N(mix=mix, route_all=route, quant_blocks=lambda x: (x, None), mm8=lambda *a, **k: None)

        def attention(layer, x, clip):
            layers.append(layer.i)
            self.assertEqual(clip.sizes, list(sizes))
            self.assertEqual(clip.rope.shape, (sum(sizes), 96))

        def feed_forward(layer, x, sizes):
            return x, torch.empty(len(x), P.HEADS * 512) if layer.moe else None

        def add_head(weights, src, h, *args):
            heads.append((layers[-1], h))
            return torch.zeros(3, 256)

        experts = N(decode_planes=lambda *args: None, add_head=add_head)
        check = Mock()
        with patch.multiple(P, WIDTH=16, selftest=N(_layer=layer, _bank=lambda gen: (bank,))), \
                patch.multiple(m, WIDTH=16, k=kernels, attention=attention, feed_forward=feed_forward, experts=experts), \
                patch.object(torch.cuda, "current_stream") as stream:
            P._step(torch.device("cpu"), sizes, check)
        self.assertEqual(layers, list(range(P.LAYERS)))
        self.assertEqual(heads, [(i, h) for i in P.EXPERT_LAYERS for h in range(P.HEADS)])
        self.assertEqual(stream.return_value.synchronize.call_count, P.LAYERS + 2)
        self.assertGreaterEqual(check.call_count, P.LAYERS + len(heads))


if __name__ == "__main__":
    unittest.main()
