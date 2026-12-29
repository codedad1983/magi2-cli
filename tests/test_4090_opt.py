"""Unit tests for RTX 4090 / consumer-GPU storage, cgroup CPU, pread staging and pipelined MoE paths."""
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
from backend import magi2 as m, stream
from backend.magi2_config import MoEConfig
from backend.weights import (
    BankReader,
    HostCache,
    Matrix,
    PinnedStaging,
    ShardWarmer,
    Swap,
    _cgroup_cpu_quota,
    _effective_cpu_count,
    _staging_copy_workers,
    readahead_workers,
)

GIB = 1024**3


class CgroupCpuAndReadersTest(unittest.TestCase):
    def test_cgroup_v2_and_v1_cpu_quota(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertIsNone(_cgroup_cpu_quota(root))

            # Cgroup v2 unlimited
            (root / "cpu.max").write_text("max 100000\n")
            self.assertIsNone(_cgroup_cpu_quota(root))

            # Cgroup v2 fractional quota (10.2 vCPUs -> ceil = 11)
            (root / "cpu.max").write_text("1020000 100000\n")
            self.assertEqual(_cgroup_cpu_quota(root), 11)

            # Cgroup v1 quota
            (root / "cpu.max").unlink()
            (root / "cpu").mkdir()
            (root / "cpu" / "cpu.cfs_quota_us").write_text("600000\n")
            (root / "cpu" / "cpu.cfs_period_us").write_text("100000\n")
            self.assertEqual(_cgroup_cpu_quota(root), 6)

            # Cgroup v1 unlimited (-1)
            (root / "cpu" / "cpu.cfs_quota_us").write_text("-1\n")
            self.assertIsNone(_cgroup_cpu_quota(root))

    def test_effective_cpu_and_copy_workers_respect_quota(self):
        with (patch("os.sched_getaffinity", create=True, return_value=set(range(64))),
              patch("backend.weights._cgroup_cpu_quota", return_value=11)):
            self.assertEqual(_effective_cpu_count(), 11)
            self.assertEqual(_staging_copy_workers(), 5)

        with (patch("os.sched_getaffinity", create=True, return_value=set(range(64))),
              patch("backend.weights._cgroup_cpu_quota", return_value=2)):
            self.assertEqual(_effective_cpu_count(), 2)
            self.assertEqual(_staging_copy_workers(), 1)

        with (patch("os.sched_getaffinity", create=True, return_value=set(range(64))),
              patch("backend.weights._cgroup_cpu_quota", return_value=None)):
            self.assertEqual(_staging_copy_workers(), 6)


class DirectPreadStagingTest(unittest.TestCase):
    @unittest.skipIf(os.name == "nt", "POSIX pread unavailable on Windows")
    def test_direct_pread_matches_safetensors_mmap_bit_for_bit(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bank.safetensors"
            torch.manual_seed(123)
            gq = torch.randint(0, 256, (8, 128, 128), dtype=torch.uint8)
            gs = torch.ones((8, 128, 16)).to(torch.float8_e4m3fn)
            gs2 = torch.linspace(0.5, 2.0, 8, dtype=torch.float32)
            meta = torch.tensor(
                list(b'{"format":"nvfp4","convrot_groupsize":256,"num_experts":8}'),
                dtype=torch.uint8,
            )
            save_file({
                "g.weight": gq,
                "g.weight_scale": gs,
                "g.weight_scale_2": gs2,
                "g.comfy_quant": meta,
            }, path)

            with safe_open(path, framework="pt", device="cpu") as f:
                mat = Matrix(f, "g", (8, 128, 256), cache=None, source=path)
                specs = mat.read_file_specs(2, 6)
                self.assertIsNotNone(specs)
                self.assertEqual(len(specs), 3)

                fd = os.open(path, os.O_RDONLY)
                try:
                    stage = PinnedStaging()
                    real_empty = torch.empty

                    def fake_pin(*a, **kw):
                        kw.pop("pin_memory", None)
                        return real_empty(*a, **kw)

                    with (patch("torch.empty", side_effect=fake_pin),
                          patch("torch.cuda.device"), patch("torch.cuda.stream")):
                        groups = (mat.read(2, 6, False), mat.read(2, 6, False))
                        out, _ = stage.stage_to(
                            groups, torch.device("cpu"), Mock(),
                            file_specs=(specs, specs), fds={str(path): fd},
                        )
                    stage.clear()
                finally:
                    os.close(fd)

            torch.testing.assert_close(out[0][0], gq[2:6], rtol=0, atol=0)
            torch.testing.assert_close(out[0][1].view(torch.uint8), gs[2:6].view(torch.uint8), rtol=0, atol=0)
            torch.testing.assert_close(out[0][2], gs2[2:6], rtol=0, atol=0)

    def test_cached_bank_skips_pread_and_pread_error_falls_back_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bank.safetensors"
            w = torch.randn((4, 64, 64), dtype=torch.bfloat16)
            save_file({"b": w}, path)

            # Cached tensor has no file spec (served from HostCache RAM copy, not pread).
            cache = HostCache(1)
            with (patch("backend.weights._MIN_CACHE_BYTES", 1024),
                  patch("psutil.virtual_memory", return_value=Mock(available=64 * GIB)),
                  safe_open(path, framework="pt", device="cpu") as f):
                mat_cached = Matrix(f, "b", w.shape, cache=cache, source=path)
                self.assertIsNone(mat_cached._file_parts)
                torch.testing.assert_close(cache.tensors["b"], w, rtol=0, atol=0)

            # Uncached tensor falls back cleanly to dst.copy_(t) if _pread_exact raises OSError.
            with safe_open(path, framework="pt", device="cpu") as f:
                mat = Matrix(f, "b", w.shape, cache=None, source=path)
                specs = mat.read_file_specs(0, 4)
                stage = PinnedStaging()
                real_empty = torch.empty

                def fake_pin(*a, **kw):
                    kw.pop("pin_memory", None)
                    return real_empty(*a, **kw)

                with (patch("torch.empty", side_effect=fake_pin),
                      patch("backend.weights._pread_exact", side_effect=OSError("simulated read error")),
                      patch("torch.cuda.device"), patch("torch.cuda.stream")):
                    out, _ = stage.stage_to(
                        (mat.read(0, 4, False),), torch.device("cpu"), Mock(),
                        file_specs=(specs,), fds={str(path): 99999},
                    )
                stage.clear()
                torch.testing.assert_close(out[0][0], w, rtol=0, atol=0)

    @unittest.skipIf(os.name == "nt", "POSIX pread unavailable on Windows")
    def test_bank_reader_closes_fds_on_exit(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bank.safetensors"
            w = torch.randn((4, 32, 32), dtype=torch.bfloat16)
            save_file({"b": w}, path)

            opened = []
            closed = []
            real_open = os.open
            real_close = os.close

            def spy_open(p, flags, *a, **kw):
                fd = real_open(p, flags, *a, **kw)
                if str(p) == str(path):
                    opened.append(fd)
                return fd

            def spy_close(fd):
                if fd in opened:
                    closed.append(fd)
                return real_close(fd)

            with (safe_open(path, framework="pt", device="cpu") as f,
                  patch("os.open", side_effect=spy_open),
                  patch("os.close", side_effect=spy_close),
                  patch("backend.weights._copy_stream", return_value=Mock())):
                mat = Matrix(f, "b", w.shape, cache=None, source=path)
                reader = BankReader(mat, mat, "cpu", True)
                reader.stream = Mock()
                reader._on_device = False
                with reader:
                    self.assertEqual(len(opened), 1)
                self.assertEqual(closed, opened)
                self.assertEqual(reader._fds, {})


class AsyncEvictAndPipelinedHeadsTest(unittest.TestCase):
    def test_shard_warmer_evicts_async_when_not_blocking_and_joins_on_exit(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = Path(tmp) / "a.bin"
            a.write_bytes(b"\x01" * (64 * 1024))
            evict_threads = []

            def slow_evict(p):
                time.sleep(0.03)
                evict_threads.append(threading.current_thread().name)

            with patch("backend.weights.evict_file", side_effect=slow_evict):
                with ShardWarmer(True, workers=1, chunk_bytes=16 * 1024, reserve_bytes=0,
                                 min_bytes=1024, available_fn=lambda: 1024**3) as warmer:
                    t0 = time.perf_counter()
                    warmer.finish_layer(a, evict=True)
                    # Should return immediately without waiting for slow_evict's 30ms sleep.
                    self.assertLess(time.perf_counter() - t0, 0.025)
                # By __exit__, async eviction must have completed cleanly on the evictor thread.
                self.assertEqual(len(evict_threads), 1)
                self.assertTrue(evict_threads[0].startswith("magi-evict"))

    @torch.inference_mode()
    def test_heads_pipelined_matches_single_head_nvfp4_exact(self):
        torch.manual_seed(99)
        moe = m.MultiHeadMoE(512, MoEConfig(num_experts=4, top_k=2, num_heads=2, expert_intermediate_size=256))
        moe.router.weight.normal_(0, 0.05)
        moe.router.expert_bias.zero_()
        E, H, d, f = moe.num_experts, moe.num_heads, moe.d_head, moe.d_expert
        qg = torch.randint(0, 256, (H * E, 2 * f, d // 2), dtype=torch.uint8)
        sg = torch.ones((H * E, 2 * f, d // 16)).to(torch.float8_e4m3fn)
        sg2 = torch.full((H * E,), 0.05)
        qd = torch.randint(0, 256, (H * E, d, f // 2), dtype=torch.uint8)
        sd = torch.ones((H * E, d, f // 16)).to(torch.float8_e4m3fn)
        sd2 = torch.full((H * E,), 0.05)
        meta = torch.tensor(
            list(f'{{"format":"nvfp4","convrot_groupsize":256,"num_experts":{H*E}}}'.encode()),
            dtype=torch.uint8,
        )
        data = {
            "g.weight": qg, "g.weight_scale": sg, "g.weight_scale_2": sg2, "g.comfy_quant": meta.clone(),
            "d.weight": qd, "d.weight_scale": sd, "d.weight_scale_2": sd2, "d.comfy_quant": meta.clone(),
        }
        handle = Mock()
        handle.keys.return_value = data.keys()
        handle.get_tensor.side_effect = data.__getitem__
        moe.source_W_gate_up = Matrix(handle, "g", (H * E, 2 * f, d))
        moe.source_W_down = Matrix(handle, "d", (H * E, d, f))

        x = torch.randn(15, 512, dtype=torch.bfloat16)
        opts = Swap(2, 5, False, False)
        routing = moe.router.weight.view(H, E, d)
        bias = moe.router.expert_bias.view(H, E)
        with BankReader(moe.source_W_gate_up, moe.source_W_down, "cpu", False) as reader:
            ref = stream._heads(
                moe, opts, lambda: None, reader, x.clone().view(15, H, d),
                torch.empty(15, H, d, dtype=x.dtype), routing, bias, limit=2048,
            )
            got = stream._heads_pipelined(
                moe, opts, lambda: None, reader, x.clone().view(15, H, d),
                torch.empty(15, H, d, dtype=x.dtype), routing, bias, limit=2048,
            )
        torch.testing.assert_close(got, ref, rtol=0, atol=0)


class ProgressiveEvictionAndFusedOpsTest(unittest.TestCase):
    def test_progressive_eviction_wakes_deferred_warmer_mid_layer(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = Path(tmp) / "layer0.bin"
            b = Path(tmp) / "layer1.bin"
            size = 512 * 1024
            a.write_bytes(b"\x01" * size)
            b.write_bytes(b"\x02" * size)

            evicted_ranges = []
            read_total = [0]
            orig_worker = ShardWarmer._read_worker

            def spy_worker(self, active, blocks, cursor, job_lock):
                read_total[0] += sum(hi - lo for blk in blocks for lo, hi in blk)
                return orig_worker(self, active, blocks, cursor, job_lock)

            # avail = 800 KiB, reserve = 128 KiB -> with layer0 (512 KiB) resident, budget = 160 KiB.
            # Remaining 352 KiB of layer1 is deferred. Progressive eviction of 400 KiB of layer0
            # raises budget to 800 - 112 - 160 - 128 = 400 KiB >= 352 KiB -> wakes layer1 immediately!
            with (patch.object(ShardWarmer, "_read_worker", spy_worker),
                  patch("backend.weights._PROGRESSIVE_EVICT_BYTES", 64 * 1024),
                  patch("backend.weights.evict_ranges", side_effect=lambda p, r: evicted_ranges.append((Path(p), list(r)))),
                  patch("backend.weights.evict_file")):
                with ShardWarmer(True, workers=1, chunk_bytes=32 * 1024, reserve_bytes=128 * 1024,
                                 min_bytes=16 * 1024, available_fn=lambda: 800 * 1024) as warmer:
                    warmer.set_current(a, size)
                    warmer.schedule(b, [(0, size)], current_bytes=size)
                    deadline = time.monotonic() + 2.0
                    while time.monotonic() < deadline:
                        with warmer._lock:
                            if warmer._active is None and warmer._deferred is not None:
                                break
                        time.sleep(0.005)
                    self.assertEqual(read_total[0], 160 * 1024)
                    # Evict 400 KiB of layer0 mid-layer -> must complete layer1 BEFORE finish_layer!
                    warmer.evict_consumed(a, [(0, 400 * 1024)], 400 * 1024)
                    deadline = time.monotonic() + 2.0
                    while time.monotonic() < deadline:
                        with warmer._lock:
                            if warmer._active is None and warmer._deferred is None and read_total[0] == size:
                                break
                        time.sleep(0.005)
                    self.assertEqual(read_total[0], size)
                    self.assertIsNone(warmer._deferred)
                    warmer.finish_layer(a, evict=True)
            self.assertEqual(evicted_ranges, [(a, [(0, 400 * 1024)])])

    def test_fused_elementwise_cpu_fallback_and_cuda_parity(self):
        from backend import grouped
        # On CPU, fused Triton helpers must cleanly decline (return None / False).
        x = torch.randn(8, 64, dtype=torch.bfloat16)
        w = torch.randn(64, dtype=torch.float32)
        self.assertIsNone(grouped.fast_rms_norm(x, w, 1e-6, torch.bfloat16))
        s = torch.randn(8, 4, 64, dtype=torch.bfloat16)
        pre = torch.randn(8, 4, dtype=torch.float32)
        out = torch.empty(8, 64, dtype=torch.bfloat16)
        self.assertFalse(grouped.fast_mhc_mix(s, pre, out))
        self.assertFalse(grouped.fast_mhc_post(s, out, s[:, :, 0], torch.randn(8, 4, 4, dtype=torch.bfloat16)))
        self.assertFalse(grouped.fast_attn_gate_mul_inplace(torch.randn(8, 4, 16, dtype=torch.bfloat16), torch.randn(8, 4)))

        if torch.cuda.is_available() and grouped.triton is not None and torch.cuda.get_device_capability()[0] >= 8:
            dev = torch.device("cuda")
            xc = torch.randn(32, 256, device=dev, dtype=torch.bfloat16)
            wc = torch.randn(256, device=dev, dtype=torch.float32)
            got_n = grouped.fast_rms_norm(xc, wc, 1e-6, torch.bfloat16)
            ref_n = m.rms_norm(xc, wc, [], 1e-6, torch.bfloat16)
            self.assertIsNotNone(got_n)
            torch.testing.assert_close(got_n.float(), ref_n.float(), rtol=0.01, atol=0.02)

            sc = torch.randn(32, 4, 256, device=dev, dtype=torch.bfloat16)
            oc = torch.randn(32, 256, device=dev, dtype=torch.bfloat16)
            hp = torch.randn(32, 4, device=dev, dtype=torch.bfloat16)
            hr = torch.randn(32, 4, 4, device=dev, dtype=torch.bfloat16)
            ref_p = m.HyperConnection.post(sc, oc, hp, hr)
            got_p = sc.clone()
            self.assertTrue(grouped.fast_mhc_post(got_p, oc, hp, hr))
            torch.testing.assert_close(got_p.float(), ref_p.float(), rtol=0.01, atol=0.02)

            prec = torch.randn(32, 4, device=dev, dtype=torch.float32)
            ref_m = torch.einsum("tn,tnc->tc", torch.sigmoid(prec).to(sc.dtype).float(), sc.float()).to(sc.dtype)
            got_m = torch.empty(32, 256, device=dev, dtype=torch.bfloat16)
            self.assertTrue(grouped.fast_mhc_mix(sc, prec, got_m))
            torch.testing.assert_close(got_m.float(), ref_m.float(), rtol=0.01, atol=0.02)

            att = torch.randn(32, 8, 64, device=dev, dtype=torch.bfloat16)
            g = torch.sigmoid(torch.randn(32, 8, device=dev, dtype=torch.float32))
            ref_a = att.float().mul(g[:, :, None]).bfloat16()
            got_a = att.clone()
            self.assertTrue(grouped.fast_attn_gate_mul_inplace(got_a, g))
            torch.testing.assert_close(got_a.float(), ref_a.float(), rtol=0.01, atol=0.02)


if __name__ == "__main__":
    unittest.main()
