"""The combined expert kernels against plain PyTorch."""
import unittest

import torch


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class ExpertKernelTests(unittest.TestCase):
    def setUp(self):
        from backend import expert_kernels

        if expert_kernels.triton is None:
            self.skipTest("Triton is not installed")
        self.k = expert_kernels
        torch.manual_seed(0)

    def test_tiles(self):
        got = self.k.tiles([70, 0, 64, 1], 64, torch.device("cpu")).tolist()
        self.assertEqual(got, [[0, 64, 0], [64, 70, 0], [70, 134, 2], [134, 135, 3]])

    def test_gate_up(self):
        from backend.native.transformer import swiglu7

        for counts in ([70, 0, 640, 1, 33], [2000, 900, 5000, 1, 700], [3, 1, 0, 2, 5]):
            f, k, rows = 256, 512, sum(counts)
            x = torch.randn(rows, k, device="cuda").bfloat16()
            w = (torch.randn(len(counts), 2 * f, k, device="cuda") / k**0.5).bfloat16()
            exact = torch.cat([swiglu7(part.float() @ w[e].float().T) for e, part in enumerate(x.split(counts))])
            got = self.k.gate_up(x, w, counts)
            self.assertLess(((got.float() - exact).norm() / exact.norm()).item(), 5e-3, counts)

    def test_weighted_sum(self):
        tokens, top, d = 1000, 8, 512
        ids, probs = torch.randint(0, 64, (tokens, top), device="cuda"), torch.rand(tokens, top, device="cuda")
        order = torch.argsort(ids.flatten(), stable=True)
        y = torch.randn(tokens * top, d, device="cuda").bfloat16()
        exact = torch.zeros(tokens, d, device="cuda").index_add_(0, order // top, y.float() * probs.flatten()[order][:, None])
        out = torch.full((tokens, 3, d), 7.0, device="cuda").bfloat16()
        self.k.weighted_sum(y, order, probs, out[:, 1])
        self.assertLess((out[:, 1].float() - exact).abs().max().item(), 0.05)
        self.assertTrue((out[:, 0] == 7).all() and (out[:, 2] == 7).all())


if __name__ == "__main__":
    unittest.main()
