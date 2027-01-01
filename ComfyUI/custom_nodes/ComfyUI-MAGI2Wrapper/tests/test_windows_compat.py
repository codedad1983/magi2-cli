"""Native Windows & cross-platform compatibility regression tests.

Covers real imports, temp safetensors streaming + file close/deletion (Windows
file-locking semantics), Linux-only API fallbacks, Triton-absent fallbacks,
ctypes 64-bit host copy guardrails, PinnedStaging fallback, BankReader thread
cancellation, HostCache/WeightSession cleanup, and low-VRAM/consumer planning.
"""
import gc
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend import grouped, magi2 as m, memory, sampler, session, stream, unpack, weights
from backend.magi2_config import ModelConfig, MoEConfig


def _mini_config():
    return ModelConfig(
        num_layers=2,
        hidden_size=64,
        head_dim=16,
        num_heads_q=4,
        num_heads_kv=2,
        text_in_channels=32,
        intermediate_size=128,
        mm_layers=[0],
        moe_config=MoEConfig(
            num_experts=4,
            top_k=2,
            num_heads=2,
            moe_layers=[1],
            expert_intermediate_size=32,
            shared_expert_intermediate_size=64,
            modality_specific_expert_intermediate_size=64,
        ),
    )


def _write_mini_checkpoint(root: Path, cfg: ModelConfig):
    torch.manual_seed(2026)
    model = m.Magi2Transformer(cfg).eval()
    for name, v in model.named_parameters():
        if "norm" not in name:
            v.data.normal_(0, 0.04)
    data = model.state_dict()
    index = {}
    for i in range(-1, cfg.num_layers):
        keep = {
            k: v
            for k, v in data.items()
            if k.startswith(("pre_adapter.", "post_adapter.") if i == -1 else f"block.layers.{i}.")
        }
        fname = f"model-{i + 2:05d}-of-00003.safetensors"
        save_file(keep, root / fname)
        index.update(dict.fromkeys(keep, fname))
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}), encoding="utf-8")
    return model


class WindowsCompatTests(unittest.TestCase):
    def test_ctypes_and_platform_guardrails(self):
        # 64-bit copy helper must work on Windows without pread, and handle >2 MiB buffers.
        self.assertIsNotNone(weights._LIBC_MEMCPY)
        if sys.platform == "win32":
            self.assertIsNone(weights._LIBC_PREAD)
            self.assertFalse(weights.supports_readahead())
        src = torch.randint(0, 255, (3 * 1024 * 1024,), dtype=torch.uint8)
        dst = torch.empty_like(src)
        weights._LIBC_MEMCPY(dst.data_ptr(), src.data_ptr(), src.nbytes)
        self.assertTrue(torch.equal(dst, src))

        # Verify 64-bit size math in _slice_ranges / _split_ranges (>4 GiB offsets).
        off = 5 * 1024**3
        hi = 12 * 1024**3
        taken, rest = weights._slice_ranges([(off, hi)], 3 * 1024**3)
        self.assertEqual(taken, [(off, 8 * 1024**3)])
        self.assertEqual(rest, [(8 * 1024**3, hi)])
        buckets = weights._split_ranges([(off, hi)], 4, 4 * 1024**3)
        self.assertEqual(len(buckets), 4)
        self.assertEqual(sum(b - a for part in buckets for a, b in part), 4 * 1024**3)

    def test_linux_only_apis_and_triton_absent_fallbacks(self):
        # Must degrade cleanly when /proc/self/io, /sys/fs/cgroup, posix_fadvise and Triton are absent.
        self.assertIsNone(sampler._storage_bytes(Path("/nonexistent/proc/self/io")))
        self.assertIsNone(weights._container_available(Path("/nonexistent/cgroup")))
        self.assertIsNone(weights._cgroup_cpu_quota(Path("/nonexistent/cgroup")))
        self.assertGreaterEqual(weights._effective_cpu_count(), 1)
        self.assertGreaterEqual(weights._staging_copy_workers(), 1)
        # evict_file must be a safe no-op on non-Linux or missing files.
        weights.evict_file(Path("/nonexistent/file.safetensors"))
        # Portable grouped_mm and swiglu7 must run cleanly without Triton.
        x = torch.randn(6, 16, dtype=torch.bfloat16)
        w = torch.randn(2, 32, 16, dtype=torch.bfloat16)
        y = grouped.grouped_mm(x, w, [2, 4], fast=True)
        self.assertEqual(y.shape, (6, 32))
        s = grouped.swiglu7(y, fast=True)
        self.assertEqual(s.shape, (6, 16))
        self.assertIsNone(unpack.fast_unpack("nvfp4", [torch.zeros((2, 128, 32), dtype=torch.uint8)]))

    def test_windows_path_traversal_rejected_and_temp_files_unlock_and_delete(self):
        cfg = _mini_config()
        tmp = tempfile.TemporaryDirectory()
        root = Path(tmp.name)
        try:
            ref_model = _write_mini_checkpoint(root, cfg)

            # Reject both forward-slash and backslash traversal names in index.
            bad_index = root / "model.safetensors.index.json"
            orig_text = bad_index.read_text(encoding="utf-8")
            for bad_name in ("..\\evil.safetensors", "sub/evil.safetensors"):
                bad_index.write_text(json.dumps({"weight_map": {"pre_adapter.a": bad_name}}), encoding="utf-8")
                with self.assertRaises(ValueError):
                    weights.inspect_checkpoint(root, cfg.num_layers)
            bad_index.write_text(orig_text, encoding="utf-8")

            files = weights.inspect_checkpoint(root, cfg.num_layers)
            self.assertEqual(len(files), cfg.num_layers + 1)

            # Full StreamingTransformer + HostCache + WeightSession pass on CPU, then close and delete!
            n = 12
            mods = torch.tensor([0, 0, 0, 0, 1, 1, 2, 2, 0, 1, 2, 0])
            args = (
                torch.randn(n, 64),
                torch.randn(3, 32),
                torch.ones(n, 10),
                mods,
                torch.randn(n, 16),
                n,
            )
            with torch.inference_mode():
                ref_out = ref_model(*args)

            ws = session.WeightSession()
            swap = weights.Swap(2, 4, True, False, ram_cache_gb=1, vram_cache_gb=0)
            with (patch("backend.weights._MIN_CACHE_BYTES", 1024),
                  patch("backend.weights._host_headroom", return_value=8 * 1024**3),
                  patch("backend.session._host_headroom", return_value=8 * 1024**3)):
                with ws.open(root, swap, "cpu", lambda: None, lambda: None, cfg, files=files) as st:
                    out1 = st(*args)
                    out2 = st(*args)
                # Second session reuse + explicit release.
                with ws.open(root, swap, "cpu", lambda: None, lambda: None, cfg, files=files) as st:
                    out3 = st(*args)
            torch.testing.assert_close(out1, ref_out, rtol=0.025, atol=0.02)
            torch.testing.assert_close(out2, out1, rtol=0, atol=0)
            torch.testing.assert_close(out3, out1, rtol=0, atol=0)

            # Drop session and force GC: on Windows, any leaked mmap/fd causes PermissionError on unlink!
            del ws, out1, out2, out3
            gc.collect()
            for f in files:
                f.unlink()
            self.assertFalse(any(f.exists() for f in files))
        finally:
            tmp.cleanup()

    def test_pinned_staging_parallel_memcpy_and_fallback_guardrails(self):
        # Verify >2 MiB CPU tensors copy cleanly via parallel _LIBC_MEMCPY on Windows/POSIX.
        stage = weights.PinnedStaging()
        big = torch.randint(-127, 128, (4, 512, 1024), dtype=torch.int8)  # 2 MiB
        small = torch.randn((4, 512), dtype=torch.float32)
        groups = ([big, small], [big.clone()])
        real_empty = torch.empty

        def fake_pin(*a, **kw):
            kw.pop("pin_memory", None)
            return real_empty(*a, **kw)

        with (patch("torch.empty", side_effect=fake_pin),
              patch("torch.cuda.device"), patch("torch.cuda.stream")):
            out, _ = stage.stage_to(groups, torch.device("cpu"), Mock())
        torch.testing.assert_close(out[0][0], big, rtol=0, atol=0)
        torch.testing.assert_close(out[0][1], small, rtol=0, atol=0)
        torch.testing.assert_close(out[1][0], big, rtol=0, atol=0)
        stage.clear()

        # Verify pin_memory failure falls back cleanly to pageable without deadlock.
        stage2 = weights.PinnedStaging()
        with (patch("torch.empty", side_effect=RuntimeError("pin unavailable")),
              patch("torch.cuda.device"), patch("torch.cuda.stream"),
              self.assertLogs("backend.weights", level="WARNING")):
            fut = stage2._get_pool().submit(stage2.stage_to, groups, torch.device("cpu"), Mock())
            out2, _ = fut.result(timeout=5.0)
        torch.testing.assert_close(out2[0][0], big, rtol=0, atol=0)
        stage2.clear()

    def test_shard_warmer_and_bank_reader_cancellation_and_file_unlock(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "shard.safetensors"
            w = torch.randn((8, 64, 64), dtype=torch.bfloat16)
            save_file({"b": w}, p)

            # ShardWarmer(True) on Windows (no posix_fadvise) must still read, cancel, and unlock files.
            with weights.ShardWarmer(True, workers=2, chunk_bytes=16 * 1024, reserve_bytes=0,
                                     min_bytes=1024, available_fn=lambda: 64 * 1024**2) as warmer:
                warmer.schedule(p, [(0, p.stat().st_size)], current_bytes=0)
                warmer.finish_layer(p, evict=True)

            # BankReader cancellation must drain pending worker before safe_open exits so file unlocks.
            staging = weights.PinnedStaging()
            started = threading.Event()
            finished = threading.Event()
            calls = [0]

            def slow_stage(groups, device, strm, **kw):
                calls[0] += 1
                if calls[0] == 2:
                    started.set()
                    time.sleep(0.05)
                    finished.set()
                return tuple([t.clone() for t in g] for g in groups), Mock()

            with (patch("backend.weights._copy_stream", return_value=Mock()),
                  patch("torch.cuda.current_stream", return_value=Mock()),
                  patch.object(torch.Tensor, "record_stream", lambda self, s: None),
                  patch.object(staging, "stage_to", side_effect=slow_stage)):
                with safe_open(p, framework="pt", device="cpu") as f:
                    mat = weights.Matrix(f, "b", w.shape, cache=None, source=p)
                    with weights.BankReader(mat, mat, "cpu", True, staging=staging) as reader:
                        reader.stream = Mock()
                        reader.pool = staging._get_pool()
                        for _ in reader.batches([(0, 2), (2, 4), (4, 6)]):
                            self.assertTrue(started.wait(timeout=2.0))
                            break
                    self.assertTrue(finished.is_set())
            staging.clear()
            gc.collect()
            p.unlink()
            self.assertFalse(p.exists())

    def test_low_vram_and_default_consumer_planning(self):
        auto = memory.requested_limits()
        # 5 GiB / 8 GiB / 16 GiB / 24 GiB consumer planning must stay safe.
        p5 = memory.fit_limits(auto, 27_391, 16, 5)
        self.assertEqual((p5.experts_per_batch, p5.token_chunk, p5.vram_cache_gb), (8, 256, 0))
        p8 = memory.fit_limits(auto, 27_391, 32, 8)
        self.assertEqual((p8.experts_per_batch, p8.token_chunk, p8.vram_cache_gb), (8, 256, 0))
        p16 = memory.fit_limits(auto, 27_391, 31, 16)
        self.assertGreater(p16.ram_cache_gb, 0)
        self.assertGreater(p16.vram_cache_gb, 0)
        self.assertLessEqual(p16.vram_cache_gb, 8)
        p24 = memory.fit_limits(auto, 27_391, 60, 24)
        self.assertGreater(p24.ram_cache_gb, 20)
        self.assertGreater(p24.vram_cache_gb, 8)


if __name__ == "__main__":
    unittest.main()
