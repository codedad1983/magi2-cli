"""The change from the small size to the full one keeps the picture and the amount of noise."""
import unittest

import torch

from backend import small_start


class SmallStartTests(unittest.TestCase):
    def test_sizes(self):
        full = (63, 45, 80)
        self.assertEqual(small_start.small_grid(full, 0.5), (63, 22, 40))
        self.assertEqual(small_start.small_grid((1, 1, 1), 0.25), (1, 1, 1))
        half, middle = small_start.small_grid(full, 0.5), small_start.small_grid(full, 0.75)
        for stages in ([(1, 0.5), (3, 0.75)], [(3, 0.75), (1, 0.5)]):  # in any order
            self.assertEqual(small_start.grids(full, stages, 6), [half, middle, middle, full, full, full])
        self.assertEqual(small_start.grids(full, [(9, 0.5)], 4), [half, half, half, full])
        self.assertEqual(small_start.grids(full, [], 2), [full, full])

    def test_resize_and_noise(self):
        torch.manual_seed(0)
        y, x = torch.meshgrid(torch.linspace(0, 1, 45), torch.linspace(0, 1, 80), indexing="ij")
        picture = torch.stack([y, x, y * x])[:, None].expand(3, 5, 45, 80)
        small = small_start.resize(picture, 22, 40)
        self.assertEqual(tuple(small.shape), (3, 5, 22, 40))
        self.assertLess((small_start.resize(small, 45, 80) - picture).abs().max().item(), 0.03)
        noise = torch.randn(3, 5, 45, 80)
        self.assertTrue(torch.equal(small_start.add_noise(picture, noise, 1.0), noise))
        self.assertTrue(torch.equal(small_start.add_noise(picture, noise, 0.0), picture))


if __name__ == "__main__":
    unittest.main()
