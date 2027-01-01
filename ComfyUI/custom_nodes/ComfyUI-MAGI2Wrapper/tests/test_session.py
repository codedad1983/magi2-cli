"""Cross-prompt reuse, isolation and cleanup without downloading a checkpoint."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, Mock

import torch

from backend import sampler, stream
from backend.session import WeightSession
from backend.weights import Swap


class SessionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.index = self.root / "model.safetensors.index.json"
        self.index.touch()
        self.files = [self.root / str(i) for i in range(41)]
        for path in self.files:
            path.touch()
        self.session = WeightSession()
        self.swap = Swap(ram_cache_gb=1)
        self.reader = Mock()
        self.reader.get_tensor.return_value = torch.ones(512, 512)
        for override in (
                patch.object(stream, "safe_open"), patch.object(stream, "_load"),
                patch("backend.weights._host_headroom", return_value=2**30),
                patch("backend.session._host_headroom", return_value=2**30)):
            override.start()
            self.addCleanup(override.stop)

    def opened(self, swap=None, device="cpu"):
        return self.session.open(self.root, swap or self.swap, device, lambda: None,
                                 lambda: None, sampler.config().arch_config, files=self.files)

    def populate(self, model):
        model.cache.get(self.reader, "weight")
        model.cache.frozen = True
        model._disk_plan = [([], 0)] * 40

    def test_reuse_across_distinct_prompts_and_seeds(self):
        seen = []

        def forward(model, video, times, audio, t):
            seen.append((model.cache, model.cache.frozen, model._disk_plan))
            self.populate(model)
            return torch.zeros_like(video), torch.zeros_like(audio)

        with patch.object(sampler, "Sequence") as seq, self.assertLogs(sampler.log, "INFO") as messages:
            seq.return_value.valid = 10
            seq.return_value.forward.side_effect = forward
            for seed in range(2):
                sampler.sample(self.root, self.swap, torch.randn((1, 5120)),
                               64, 64, 0.5, 12.5, 1, seed, "cpu", files=self.files, session=self.session)
        self.assertIn("MAGI-2 reusing", "\n".join(messages.output))
        self.assertIs(seen[0][0], seen[1][0])
        self.assertFalse(seen[0][1])
        self.assertTrue(seen[1][1])
        self.assertEqual(len(seen[1][2]), 40)
        self.reader.get_tensor.assert_called_once_with("weight")

    def test_changed_files_device_or_budget_drop_old_cache(self):
        for change in (self.index, self.files[-1], "device", "swap"):
            with self.subTest(change=change):
                with self.opened() as model:
                    self.populate(model)
                if isinstance(change, Path):
                    change.write_bytes(b"replaced")
                with self.opened(Swap(ram_cache_gb=2) if change == "swap" else self.swap,
                                 "cuda:1" if change == "device" else "cpu") as other:
                    self.assertIsNot(model.cache, other.cache)
                    self.assertIsNone(other._disk_plan)

    def test_non_reentrant_and_cancellation_drops_weights(self):
        with self.opened() as model:
            self.populate(model)
            with self.assertRaisesRegex(RuntimeError, "in use"), self.opened():
                self.fail("concurrent use")
        with self.assertRaises(InterruptedError), self.opened() as second:
            self.assertIs(model.cache, second.cache)
            raise InterruptedError
        with self.opened() as fresh:
            self.assertFalse(fresh.cache.tensors)
            self.assertIsNone(fresh._disk_plan)

    def test_no_reuse_of_incomplete_or_unsafe_cache(self):
        with self.opened() as first:
            self.populate(first)
            first.cache.frozen = False
        with self.opened() as next_model:
            self.assertFalse(next_model.cache.tensors)
            self.populate(next_model)
        with patch("backend.session._host_headroom", return_value=0), self.opened() as fresh:
            self.assertFalse(fresh.cache.tensors)

    def test_reuse_survives_non_budget_swap_changes(self):
        first_swap = Swap(32, 1024, True, True, ram_cache_gb=1, vram_cache_gb=0)
        second_swap = Swap(16, 512, False, False, ram_cache_gb=1, vram_cache_gb=0)
        with self.opened(first_swap) as first:
            self.populate(first)
        with self.opened(second_swap) as second:
            self.assertIs(first.cache, second.cache)
            self.assertEqual(len(second._disk_plan), 40)
            self.assertEqual(second.options, second_swap)

    def test_retained_gib_and_budget_canonicalize_cuda_device(self):
        with (patch("torch.cuda.current_device", return_value=0),
              patch("backend.weights._cuda_headroom", return_value=16 * 2**30),
              patch("backend.session._cuda_headroom", return_value=16 * 2**30)):
            with self.opened(self.swap, "cuda") as model:
                self.populate(model)
            expected = model.cache.used_gib()
            for dev in ("cuda", torch.device("cuda"), "cuda:0", torch.device("cuda:0")):
                with self.subTest(device=dev):
                    self.assertEqual(self.session.retained_gib(dev), expected)
                    self.assertEqual(self.session.retained_budget(dev), (1, 0))
            self.assertEqual(self.session.retained_gib("cuda:1"), (0, 0))
            self.assertIsNone(self.session.retained_budget("cuda:1"))
            self.assertEqual(self.session.retained_gib("cpu"), (0, 0))
            self.assertIsNone(self.session.retained_budget("cpu"))

    def test_drop_and_cancellation_release_stale_state_and_tensors(self):
        with self.opened() as model:
            self.populate(model)
            old_cache = model.cache
        with self.opened(Swap(ram_cache_gb=2)) as rebuilt:
            self.assertIsNot(old_cache, rebuilt.cache)
            self.assertFalse(old_cache.tensors)
            self.assertEqual(old_cache.used_gib(), (0, 0))
            self.populate(rebuilt)
            rebuilt_cache = rebuilt.cache

        # Cancellation clears both the session state and the live cache tensors immediately.
        with self.assertRaises(InterruptedError), self.opened(Swap(ram_cache_gb=2)) as cancelled:
            self.assertIs(cancelled.cache, rebuilt_cache)
            raise InterruptedError
        self.assertFalse(rebuilt_cache.tensors)
        self.assertEqual(self.session.retained_gib("cpu"), (0, 0))
        self.assertIsNone(self.session.retained_budget("cpu"))
        self.assertIsNone(self.session._key)

        # Dropping stale weights leaves the shared CUDA allocator alone.
        with (patch("torch.cuda.is_available", return_value=True),
              patch("torch.cuda.empty_cache") as empty_cache):
            with self.opened() as model:
                self.populate(model)
                model.cache.vram_used = 2**30
            with self.opened(Swap(ram_cache_gb=2)):
                pass
            empty_cache.assert_not_called()

    def test_multi_prompt_comfyui_loop_reuses_cache_through_plan_clip(self):
        from backend.memory import plan_clip, requested_limits

        gib = 1024**3
        options = requested_limits()
        seen = []

        def forward(model, video, times, audio, t):
            seen.append((model.cache, model.cache.frozen, model.options))
            if not model.cache.frozen:
                model.cache.get(self.reader, "weight")
                model.cache.ram_used = int(13.8 * gib)
                model.cache.frozen = True
                model._disk_plan = [([], 0)] * 40
            return torch.zeros_like(video), torch.zeros_like(audio)

        # Prompt 1: 27.8 GiB available RAM -> plans 13.875 GiB RAM cache on CPU.
        # Prompt 2: available RAM increases slightly -> plan_clip keeps 13.875 GiB and reuses cache.
        avail_ram_seq = [int(27.8 * gib), int(14.5 * gib)]
        with (patch.object(sampler, "Sequence") as seq,
              patch("backend.memory._available_ram", side_effect=avail_ram_seq),
              self.assertLogs(sampler.log, "INFO") as messages):
            seq.return_value.valid = 10
            seq.return_value.forward.side_effect = forward
            for seed in range(2):
                planned = plan_clip(options, 27_391 + seed * 40, "cpu", self.session)
                sampler.sample(self.root, planned, torch.randn((1, 5120)),
                               64, 64, 0.5, 12.5, 1, seed, "cpu", files=self.files, session=self.session)
        self.assertIn("MAGI-2 reusing", "\n".join(messages.output))
        self.assertIs(seen[0][0], seen[1][0])
        self.assertEqual(seen[0][2].ram_cache_gb, 13.875)
        self.assertEqual(seen[1][2].ram_cache_gb, 13.875)
        self.reader.get_tensor.assert_called_once_with("weight")
