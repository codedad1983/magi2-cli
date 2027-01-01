"""The reader's thread may take a layer's numbers out of the plan the moment they are in it. The step's own thread must not look there again. Without a card: python tests/test_quick_reader.py"""
import os, sys
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import tests.fake_card  # noqa
from engine import loader as L


class Quick(dict):
    """As if the reader's thread always came in between."""
    def __setitem__(self, layer, found):
        super().__setitem__(layer, found)
        plan.learn(layer)


plan = L.Plan([1., 2., 4.], torch.tensor([[.28] * 32, [.115] * 32, [.04] * 32]), torch.ones(2, 3), [2.] * 3)
plan.coming = Quick()
for step in range(3):
    for layer in range(2):
        energy = torch.rand(16, 3, 256)
        plan.saw(layer, energy)
        assert torch.equal(plan.seen[step][layer][0], energy) and not plan.coming
print("ok")
