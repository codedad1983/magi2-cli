"""Attention to the seconds nearby: the plan covers every row once, and the result is the one of a mask."""
import unittest

import torch

from backend import local_attention


class LocalAttentionTests(unittest.TestCase):
    def test_plan(self):
        for frames, per_frame, audio, valid, window, start in ((63, 40, 431, 3100, 25, 3), (94, 8, 1292, 2100, 32, 0), (10, 4, 0, 40, 3, 1)):
            parts = local_attention.plan(frames, per_frame, audio, valid, window, start)
            seen = torch.zeros(valid, dtype=torch.int)
            for part in parts:
                keys = torch.zeros(valid, dtype=torch.int)
                for lo, hi in part.keys:
                    keys[lo:hi] += 1
                self.assertLessEqual(keys.max().item(), 1)
                self.assertTrue(keys[frames * per_frame + audio:].all())  # text and references
                self.assertTrue(keys[:start * per_frame].all())
                for lo, hi in part.queries:
                    seen[lo:hi] += 1
                    self.assertTrue(keys[lo:hi].all())  # a part sees itself
            self.assertTrue(torch.all(seen == 1))
        self.assertIsNone(local_attention.plan(20, 4, 10, 100, 18, 2))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    @torch.no_grad()
    def test_same_as_a_mask(self):
        torch.manual_seed(0)
        frames, per_frame, audio, text = 30, 40, 200, 50
        valid, rows = frames * per_frame + audio + text, frames * per_frame + audio + text + 6
        q = torch.randn(rows, 16, 128, device="cuda").bfloat16()
        k, v = (torch.randn(rows, 2, 128, device="cuda").bfloat16() for _ in range(2))
        sinks = torch.randn(16, device="cuda")
        parts = local_attention.plan(frames, per_frame, audio, valid, 10, 2)
        mask = torch.zeros(valid, valid, dtype=torch.bool, device="cuda")
        for part in parts:
            for a, b in part.queries:
                for c, d in part.keys:
                    mask[a:b, c:d] = True
        logits = torch.einsum("qhd,khd->hqk", q[:valid].float(), k[:valid].float().repeat_interleave(8, 1)) * 128**-0.5
        logits = logits.masked_fill(~mask, float("-inf"))
        total = torch.logaddexp(logits.logsumexp(-1), sinks[:, None])
        exact = torch.einsum("hqk,khd->qhd", (logits - total[..., None]).exp(), v[:valid].float().repeat_interleave(8, 1))
        got = local_attention.attention(q, k, v, sinks, valid, parts, "Default")
        self.assertLess(((got[:valid].float() - exact).norm() / exact.norm()).item(), 0.01)
        self.assertEqual(got[valid:].abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
