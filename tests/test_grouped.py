import unittest

import torch
import torch.nn.functional as F

from backend import grouped


class GroupedTest(unittest.TestCase):
    def compare(self, device, dtype, n, k, counts, *, fast=True):
        x = torch.randn((sum(counts), k), device=device, dtype=dtype)
        w = torch.empty((len(counts), n, k), device=device, dtype=dtype).normal_(std=k**-0.5)
        # Check against an FP32 reference. cuBLAS may use a reduced BF16
        # reduction for long inputs, where even a correct FP32 accumulator
        # will produce different low bits.
        expected = torch.cat([F.linear(a.float(), b.float()) for a, b in zip(x.split(counts), w)])
        result = grouped.grouped_mm(x, w, counts, fast=fast)
        self.assertEqual(result.shape, (len(x), n))
        self.assertEqual(result.dtype, dtype)
        if dtype == torch.bfloat16 and result.numel():
            relative = (result.float() - expected).norm() / expected.norm()
            self.assertLess(float(relative), 0.003)
            torch.testing.assert_close(result.float(), expected, rtol=0.005, atol=0.001)
        else:
            torch.testing.assert_close(result.float(), expected)

    def test_portable(self):
        for fast in [False, True]:
            self.compare("cpu", torch.float32, 13, 19, [3, 0, 7, 0, 2], fast=fast)
            self.compare("cpu", torch.bfloat16, 128, 64, [0, 0, 0], fast=fast)

    def test_bad_counts(self):
        for counts in ([1, 2], [1], [-1, 3]):
            with self.assertRaises(ValueError):
                grouped.grouped_mm(torch.zeros(2, 4), torch.zeros(2, 5, 4), counts)

    def test_strided_input(self):
        x = torch.randn(4, 3).T
        w = torch.randn(3, 4, 5).transpose(1, 2)
        actual = grouped.grouped_mm(x, w, [1, 0, 2])
        torch.testing.assert_close(actual, torch.cat([x[:1] @ w[0].T, x[1:] @ w[2].T]))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda(self):
        for n, k in [(4096, 512), (512, 2048)]:
            for counts in ([1, 0, 7, 33, 0], [1, 0, 99, 253, 2], [0, 1581, 1, 0]):
                self.compare("cuda", torch.bfloat16, n, k, counts)
        if grouped.triton is not None and torch.cuda.get_device_capability()[0] >= 8:
            self.assertFalse(grouped._failed_devices)


if __name__ == "__main__":
    unittest.main()
