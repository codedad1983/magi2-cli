"""A LoRA can be limited to some of the steps."""
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

from backend.lora import active, load_lora_entries, schedule


class LoraStepsTests(unittest.TestCase):
    def test_steps(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "a.safetensors"
            save_file({"block.layers.3.x.lora_A": torch.ones(2, 4), "block.layers.3.x.lora_B": torch.ones(4, 2)}, str(path))
            def steps(**spec):
                entry = load_lora_entries([{"path": path, "strength": 0.5, **spec}])["block.layers.3.x"]
                return [i + 1 for i in range(8) if active(entry, i)]
            self.assertEqual(steps(), list(range(1, 9)))
            self.assertEqual(steps(first_step=5), [5, 6, 7, 8])
            self.assertEqual(steps(first_step=2, last_step=3), [2, 3])
            self.assertEqual(steps(first_step=1, last_step=0), list(range(1, 9)))

    def test_short_steps_without_lora(self):
        even = torch.linspace(1, 0, 9)
        for loras in (None, [], [{"first_step": 1}], [{"first_step": 9}], [{"first_step": 5}, {"first_step": 1}]):
            self.assertTrue(torch.equal(schedule(loras, 8), even))
        late = schedule([{"first_step": 5}], 8)
        self.assertEqual(late.tolist(), [1, .9375, .875, .8125, .75, .5625, .375, .1875, 0])
        self.assertTrue(torch.equal(schedule([{"first_step": 5}], 16), torch.linspace(1, 0, 17)))


if __name__ == "__main__":
    unittest.main()
