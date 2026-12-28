"""Cache budgets, sampler diagnostics and checkpoint path reuse without a GPU."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend import sampler, stream
from backend.weights import HostCache, Swap, _container_available, _host_headroom

GIB = 1024**3


class CacheTest(unittest.TestCase):
    def test_pod_limits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertIsNone(_container_available(root))
            (root / "memory.max").write_text("max")
            self.assertIsNone(_container_available(root))
            (root / "memory.max").write_text(str(60 * GIB))
            (root / "memory.current").write_text(str(56 * GIB))
            (root / "memory.stat").write_text(f"inactive_file {16 * GIB}\n")
            self.assertEqual(_container_available(root), 20 * GIB)
        with (patch("psutil.virtual_memory", return_value=Mock(available=384 * GIB)),
              patch("backend.weights._container_available", return_value=20 * GIB)):
            self.assertEqual(_host_headroom(), 12 * GIB)

    def test_host_pressure_leaves_room_for_smaller_gpu_tensors(self):
        cache = HostCache(16)
        cache.device = torch.device("cuda")
        cache.vram_remaining = GIB
        reader = Mock()
        large, small = Mock(nbytes=2 * GIB), Mock(nbytes=GIB // 2)
        reader.get_tensor.side_effect = [large, small, large]
        with patch("psutil.virtual_memory", return_value=Mock(available=9 * GIB)) as info:
            self.assertEqual(cache.limits_gib(), (1, 1))
            self.assertIs(cache.get(reader, "a"), large)
            self.assertFalse(cache.frozen)
            self.assertEqual(cache.remaining, 0)
            self.assertIs(cache.get(reader, "b"), small.to.return_value)
            self.assertIs(cache.get(reader, "b"), small.to.return_value)
            self.assertIs(cache.get(reader, "c"), large)
            self.assertEqual(info.call_count, 2)
        self.assertEqual(cache.used_gib(), (0, 0.5))
        self.assertEqual(cache.vram_remaining, GIB // 2)

    def test_vram_oom_does_not_inflate_cache_usage(self):
        reader = Mock()
        data = Mock(nbytes=GIB)
        data.to.side_effect = torch.cuda.OutOfMemoryError()
        reader.get_tensor.return_value = data
        cache = HostCache(4)
        cache.vram_remaining = 2 * GIB
        with patch("psutil.virtual_memory", return_value=Mock(available=20 * GIB)):
            self.assertIs(cache.get(reader, "a"), data.clone.return_value)
            self.assertEqual(cache.used_gib(), (1, 0))

    def test_optional_storage_counters(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "io"
            self.assertIsNone(sampler._storage_bytes(path))
            path.write_text("rchar: 500\nread_bytes: 0\nwrite_bytes: 1234\n")
            self.assertEqual(sampler._storage_bytes(path), 0)
            path.write_text("read_bytes: 240100000000\n")
            self.assertEqual(sampler._storage_bytes(path), 240100000000)
            path.write_text("read_bytes: unknown\n")
            self.assertIsNone(sampler._storage_bytes(path))

    def test_sampler_reuses_shards_and_reports_once(self):
        files = [Path(f"shard-{i}") for i in range(41)]
        with (patch.object(stream, "inspect_checkpoint") as inspect,
              patch.object(stream, "safe_open"), patch.object(stream, "_load"),
              patch.object(sampler, "Sequence") as seq, patch.object(sampler.grouped, "triton", None),
              patch("psutil.virtual_memory", return_value=Mock(available=12 * GIB)),
              patch.object(sampler, "_storage_bytes", side_effect=[2, 240100000002, None, None]),
              self.assertLogs(sampler.log, level="INFO") as messages):
            seq.return_value.valid = 10

            def forward(model, video, times, audio, t):
                self.assertEqual(model.files, files)
                reader = Mock()
                reader.get_tensor.return_value = Mock(nbytes=GIB // 2)
                model.cache.get(reader, "example")
                return torch.zeros_like(video), torch.zeros_like(audio)

            seq.return_value.forward.side_effect = forward
            sampler.sample("unused", Swap(ram_cache_gb=8), torch.zeros((1, 5120)),
                           64, 64, 0.5, 12.5, 2, 1, "cpu", files=files)
            inspect.assert_not_called()
            self.assertEqual(seq.return_value.forward.call_count, 2)
        lines = "\n".join(messages.output)
        self.assertEqual(lines.count("Triton is unavailable"), 1)
        self.assertEqual(lines.count("ComfyUI read 240.10 GB from storage"), 1)
        self.assertEqual(lines.count("initial cache limits are 4.00 GiB of RAM"), 1)
        self.assertEqual(lines.count("cached 0.50 GiB in RAM and 0.00 GiB in VRAM after step 1"), 1)

    def test_missing_prechecked_shard(self):
        with self.assertRaisesRegex(ValueError, "layer shards"):
            stream.StreamingTransformer("unused", Swap(), "cpu", lambda: None, lambda: None, files=[])


if __name__ == "__main__":
    unittest.main()
