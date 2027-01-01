"""python tests/test_soft_limit.py on the CPU: loud peaks are lowered softly, everything else stays."""
import importlib.util
import unittest
from pathlib import Path

import torch

spec = importlib.util.spec_from_file_location("soft_limit", Path(__file__).resolve().parents[1] / "engine" / "soft_limit.py")
L = importlib.util.module_from_spec(spec)
spec.loader.exec_module(L)
RATE = 44100


def tone(seconds=1., level=.5):
    t = torch.arange(int(seconds * RATE)) / RATE
    return torch.stack((torch.sin(2 * torch.pi * 220 * t), torch.sin(2 * torch.pi * 330 * t)))[None] * level


class Limit(unittest.TestCase):
    def test_quiet(self):
        x = tone()
        self.assertIs(L.limit(x, RATE), x)
        self.assertEqual(L.limit(x[..., :0], RATE).shape[-1], 0)

    def test_places(self):
        x = tone()
        for at, level in ((0, 1.4), (20000, -1.9), (20300, 1.2), (44099, 1.01)):
            x[0, 1, at] = level
        old, y = x.clone(), L.limit(x, RATE)
        self.assertTrue(torch.equal(x, old))
        self.assertLessEqual(float(y.abs().max()), .9801)
        changed = (y != x).any(1)[0].nonzero()[:, 0]
        for a in changed.tolist():
            self.assertTrue(min(abs(a - p) for p in (0, 20000, 20300, 44099)) <= 450)
        gain = (y[0, 0] / x[0, 0])[x[0, 0].abs() > .05]
        self.assertGreater(float(gain.min()), .5)
        self.assertLess(float((y[0, 0] - x[0, 0]).diff().abs().max()), .05)      # no jump in the other channel

    def test_long_and_two(self):
        x = torch.cat((tone(level=1.8), tone(level=.9)))
        y = L.limit(x, RATE)
        self.assertLessEqual(float(y[0].abs().max()), .9801)
        self.assertTrue(torch.equal(y[1], x[1]))

    def test_from_decode(self):
        with torch.inference_mode():                                        # as Decode makes it, and limit() runs outside of it
            x = tone(level=.9).clone()
            x[0, 0, 5000] = 1.6
        old, y = x.clone(), L.limit(x, RATE)
        self.assertTrue(torch.equal(x, old))
        self.assertLessEqual(float(y.abs().max()), .9801)
        y[0, 0, 0] = 0                                                       # the nodes behind it may write into the sound


if __name__ == "__main__":
    unittest.main()
