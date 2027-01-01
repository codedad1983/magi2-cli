"""Synthetic ConvRot checks. Run with python tests/test_convrot_card.py on CUDA."""
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent))
from engine import experts, one_size, selftest


def fixture(rows, packed_width):
    gen = torch.Generator().manual_seed(rows)
    packed = torch.randint(256, (3, rows, packed_width), dtype=torch.uint8, generator=gen)
    packed[0, 0, :256] = torch.arange(256).byte()
    packed[-1, -1, -2:] = torch.tensor([0x78, 0x8F])
    scales = torch.arange(1, 3 * rows + 1, dtype=torch.float32).view(3, rows) / 65536
    return packed, scales


def unpack(packed):
    def signed(n):
        return n if n < 8 else n - 16

    pairs = torch.tensor([(signed(b % 16), signed(b // 16)) for b in range(256)], dtype=torch.int8)
    return pairs[packed.long()].flatten(-2)


class ConvRot(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_experts(self):
        gate, gs = fixture(4096, 256)
        down, ds = fixture(512, 1024)
        bank = one_size.decode_convrot(gate.cuda(), gs.cuda(), down.cuda(), ds.cuda())
        g, d = experts.plain(bank)
        for actual, packed, scale, expected_scale in ((g, gate, bank[1], gs), (d, down, bank[3], ds)):
            actual = actual.cpu()
            self.assertEqual(actual[-1, -1, -4:].tolist(), [-8, 7, -1, -8])
            torch.testing.assert_close(actual, unpack(packed), rtol=0, atol=0)
            torch.testing.assert_close(scale.cpu(), expected_scale, rtol=0, atol=0)

    def test_rotation(self):
        # Each pair of base-four digits on the antidiagonal contributes a minus sign.
        i = torch.arange(256)
        h = torch.ones(256, 256) / 16
        for stride in (1, 4, 16, 64):
            digit = (i // stride) % 4
            h[digit[:, None] + digit == 3] *= -1
        x = torch.cat((torch.eye(256), torch.eye(256).flip(0)), dim=1)
        torch.testing.assert_close(selftest._turn(x), torch.cat((h, h.flip(0)), dim=1), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
