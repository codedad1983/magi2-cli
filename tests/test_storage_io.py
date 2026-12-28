"""Storage-bound I/O, access-order warming, modest-RAM recovery and staging tests."""
import json
import os
import struct
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.weights import (
    BankReader,
    Matrix,
    PinnedStaging,
    ShardWarmer,
    _merge_ranges,
    _order_shard_ranges,
    _slice_ranges,
    uncached_file_ranges,
)

KIB = 1024
MIB = 1024**2


def _make_moe_shard(path, *, experts=16, dim=256, fmt="nvfp4"):
    """Create a realistic miniature MAGI-2 MoE safetensors shard on disk."""
    tensors = {
        "block.layers.4.attention.linear_qkv.weight": torch.randint(0, 255, (256, 128), dtype=torch.uint8),
        "block.layers.4.attention.linear_proj.weight": torch.randint(0, 255, (256, 128), dtype=torch.uint8),
        "block.layers.4.mlp.split_linear.weight": torch.randint(0, 255, (128, 128), dtype=torch.uint8),
        "block.layers.4.mlp.merge_linear.weight": torch.randint(0, 255, (128, 128), dtype=torch.uint8),
        "block.layers.4.mlp.shared_gate_up_proj.weight": torch.randint(0, 255, (256, 128), dtype=torch.uint8),
        "block.layers.4.mlp.shared_down_proj.weight": torch.randint(0, 255, (128, 128), dtype=torch.uint8),
        "block.layers.4.mlp.modality_gate_up_proj.weight": torch.randint(0, 255, (256, 128), dtype=torch.uint8),
        "block.layers.4.mlp.modality_down_proj.weight": torch.randint(0, 255, (128, 128), dtype=torch.uint8),
        "block.layers.4.mlp.moe_mlp.router.weight": torch.randn((experts, 64), dtype=torch.float32),
    }
    if fmt == "nvfp4":
        tensors["block.layers.4.mlp.moe_mlp.W_gate_up.weight"] = torch.randint(
            0, 255, (experts, dim * 2, dim // 2), dtype=torch.uint8)
        tensors["block.layers.4.mlp.moe_mlp.W_gate_up.weight_scale"] = torch.ones(
            (experts, dim * 2, dim // 16), dtype=torch.float8_e4m3fn)
        tensors["block.layers.4.mlp.moe_mlp.W_gate_up.weight_scale_2"] = torch.ones(experts)
        tensors["block.layers.4.mlp.moe_mlp.W_down.weight"] = torch.randint(
            0, 255, (experts, dim, dim // 2), dtype=torch.uint8)
        tensors["block.layers.4.mlp.moe_mlp.W_down.weight_scale"] = torch.ones(
            (experts, dim, dim // 16), dtype=torch.float8_e4m3fn)
        tensors["block.layers.4.mlp.moe_mlp.W_down.weight_scale_2"] = torch.ones(experts)
    elif fmt == "int8_tensorwise":
        tensors["block.layers.4.mlp.moe_mlp.W_gate_up.weight"] = torch.randint(
            -127, 128, (experts, dim * 2, dim), dtype=torch.int8)
        tensors["block.layers.4.mlp.moe_mlp.W_gate_up.weight_scale"] = torch.ones((experts, dim * 2, 1))
        tensors["block.layers.4.mlp.moe_mlp.W_down.weight"] = torch.randint(
            -127, 128, (experts, dim, dim), dtype=torch.int8)
        tensors["block.layers.4.mlp.moe_mlp.W_down.weight_scale"] = torch.ones((experts, dim, 1))
    elif fmt == "bf16":
        tensors["block.layers.4.mlp.moe_mlp.W_gate_up"] = torch.randn((experts, dim * 2, dim), dtype=torch.bfloat16)
        tensors["block.layers.4.mlp.moe_mlp.W_down"] = torch.randn((experts, dim, dim), dtype=torch.bfloat16)
    save_file(tensors, path)
    return tensors


class AccessOrderPlanningTest(unittest.TestCase):
    def test_paired_bank_ordering_is_exact_partition_and_interleaves_banks(self):
        for fmt in ("nvfp4", "int8_tensorwise", "bf16"):
            with self.subTest(fmt=fmt), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / f"layer-{fmt}.safetensors"
                _make_moe_shard(path, experts=16, dim=256, fmt=fmt)
                ranges = uncached_file_ranges(path, None, min_bytes=KIB)
                ordered = _order_shard_ranges(path, ranges, chunk_bytes=16 * KIB)

                # Exact partition invariant: zero missing, zero duplicate bytes.
                self.assertEqual(_merge_ranges(ordered), _merge_ranges(ranges))
                self.assertEqual(
                    sum(b - a for a, b in ordered),
                    sum(b - a for a, b in ranges),
                )

                # Inspect tensor offsets in the file to verify paired early coverage.
                with path.open("rb") as f:
                    hlen, = struct.unpack("<Q", f.read(8))
                    hdr = json.loads(f.read(hlen))
                base = 8 + hlen
                gkey = next(k for k in hdr if k.endswith((".W_gate_up.weight", ".W_gate_up")))
                dkey = next(k for k in hdr if k.endswith((".W_down.weight", ".W_down")))
                g0, g1 = base + hdr[gkey]["data_offsets"][0], base + hdr[gkey]["data_offsets"][1]
                d0, d1 = base + hdr[dkey]["data_offsets"][0], base + hdr[dkey]["data_offsets"][1]

                # Even a 30% prefix budget must already warm the start of BOTH W_gate_up and W_down.
                total = sum(b - a for a, b in ordered)
                prefix, rest = _slice_ranges(ordered, int(total * 0.30))
                self.assertEqual(_merge_ranges(prefix + rest), _merge_ranges(ranges))
                self.assertTrue(any(a <= g0 < b for a, b in prefix), "W_gate_up[0] missing from 30% prefix")
                self.assertTrue(any(a <= d0 < b for a, b in prefix), "W_down[0] missing from 30% prefix")
                # Neither bank should be 100% warmed before the other even starts.
                self.assertFalse(any(a < g1 <= b for a, b in prefix))
                self.assertFalse(any(a < d1 <= b for a, b in prefix))

    def test_partial_cached_bank_and_non_safetensors_fall_back_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            shard = Path(tmp) / "partial.safetensors"
            _make_moe_shard(shard, experts=8, dim=128, fmt="nvfp4")
            # Cache W_down completely: only W_gate_up remains uncached -> raw ranges unchanged.
            ranges = uncached_file_ranges(
                shard, {"block.layers.4.mlp.moe_mlp.W_down.weight"}, min_gap=KIB, min_bytes=KIB
            )
            ordered = _order_shard_ranges(shard, ranges, chunk_bytes=16 * KIB)
            self.assertEqual(ordered, ranges)

            # Non-safetensors binary file falls back cleanly to raw ranges.
            raw = Path(tmp) / "raw.bin"
            raw.write_bytes(b"\x00" * (256 * KIB))
            self.assertEqual(_order_shard_ranges(raw, [(0, 256 * KIB)], 16 * KIB), [(0, 256 * KIB)])


class ModestRamWarmerTest(unittest.TestCase):
    def _record_reads(self, warmer_cls=ShardWarmer):
        """Wrap ShardWarmer._read_worker to record exact (path, [(a, b), ...]) read per job."""
        log = []
        lock = threading.Lock()
        orig = warmer_cls._read_worker

        def wrapped(self, active, blocks, cursor, job_lock):
            with lock:
                if not any(entry[0] is active for entry in log):
                    spans = [span for blk in blocks for span in blk]
                    log.append((active, active.path, spans))
            return orig(self, active, blocks, cursor, job_lock)

        return log, patch.object(warmer_cls, "_read_worker", wrapped)

    def test_partial_budget_completes_remainder_after_prev_eviction(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = Path(tmp) / "layer0.bin"
            b = Path(tmp) / "layer1.bin"
            size = 512 * KIB
            a.write_bytes(b"\x01" * size)
            b.write_bytes(b"\x02" * size)

            # avail = 900 KiB, reserve = 128 KiB -> alongside 512 KiB layer0, budget = 260 KiB (< 512 KiB).
            # After evicting layer0, budget = 900 - 260 - 128 = 512 KiB -> completes remaining 252 KiB!
            log, spy = self._record_reads()
            evicted = []
            with spy, patch("backend.weights.evict_file", side_effect=evicted.append):
                with ShardWarmer(True, workers=2, chunk_bytes=32 * KIB, reserve_bytes=128 * KIB,
                                 min_bytes=16 * KIB, available_fn=lambda: 900 * KIB) as warmer:
                    warmer.schedule(b, [(0, size)], current_bytes=size)
                    # Wait briefly for the first partial warm to finish before evicting layer0.
                    deadline = time.monotonic() + 2.0
                    while time.monotonic() < deadline:
                        with warmer._lock:
                            if warmer._active is None and warmer._deferred is not None:
                                break
                        time.sleep(0.005)
                    self.assertEqual(len(log), 1)
                    first_spans = log[0][2]
                    self.assertEqual(sum(hi - lo for lo, hi in first_spans), 260 * KIB)

                    # Evict layer0 -> triggers remainder warming of layer1!
                    warmer.finish_layer(a, evict=True)
                    warmer.finish_layer(b, evict=False)
                # Ensure all tasks finished.

            self.assertEqual(evicted, [a])
            self.assertEqual(len(log), 2)
            second_spans = log[1][2]
            self.assertEqual(sum(hi - lo for lo, hi in second_spans), size - 260 * KIB)
            # Zero overlap and exact full coverage of layer1.
            self.assertEqual(_merge_ranges(first_spans + second_spans), [(0, size)])

    def test_zero_budget_defers_until_prev_eviction_and_never_overruns(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = Path(tmp) / "layer0.bin"
            b = Path(tmp) / "layer1.bin"
            size = 512 * KIB
            a.write_bytes(b"\x01" * size)
            b.write_bytes(b"\x02" * size)

            # avail = 600 KiB, reserve = 128 KiB -> alongside 512 KiB layer0, budget = -40 KiB (< 0).
            # Must read 0 bytes while layer0 is resident, then warm 472 KiB once layer0 is evicted.
            log, spy = self._record_reads()
            with spy, patch("backend.weights.evict_file"):
                with ShardWarmer(True, workers=2, chunk_bytes=32 * KIB, reserve_bytes=128 * KIB,
                                 min_bytes=16 * KIB, available_fn=lambda: 600 * KIB) as warmer:
                    warmer.schedule(b, [(0, size)], current_bytes=size)
                    self.assertEqual(log, [])  # Zero overrun while layer0 is resident.
                    # Non-evicting finish must NOT start deferred layer1.
                    warmer.finish_layer(a, evict=False)
                    self.assertEqual(log, [])
                    # Evicting finish frees layer0 -> launches layer1 up to avail - reserve = 472 KiB.
                    warmer.finish_layer(a, evict=True)
                    deadline = time.monotonic() + 2.0
                    while time.monotonic() < deadline:
                        with warmer._lock:
                            if warmer._active is None and log:
                                break
                        time.sleep(0.005)
            self.assertEqual(len(log), 1)
            self.assertEqual(log[0][1], b)
            self.assertEqual(sum(hi - lo for lo, hi in log[0][2]), 472 * KIB)

    def test_finish_layer_evicts_before_launching_queued_next_shard(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = Path(tmp) / "layer0.bin"
            b = Path(tmp) / "layer1.bin"
            size = 512 * KIB
            a.write_bytes(b"\x01" * size)
            b.write_bytes(b"\x02" * size)

            events = []
            started_a = threading.Event()
            release_a = threading.Event()
            orig_worker = ShardWarmer._read_worker

            def gated_worker(self, active, blocks, cursor, job_lock):
                if active.path == a:
                    started_a.set()
                    release_a.wait(timeout=2.0)
                else:
                    events.append(("start", active.path.name, sum(hi - lo for blk in blocks for lo, hi in blk)))
                return orig_worker(self, active, blocks, cursor, job_lock)

            def on_evict(path):
                events.append(("evict", Path(path).name))

            # avail = 640 KiB, reserve = 128 KiB -> budget with current_bytes=512 KiB is 0,
            # but AFTER evict_file(layer0) budget with current_bytes=0 is 512 KiB (100% of layer1!).
            with (patch.object(ShardWarmer, "_read_worker", gated_worker),
                  patch("backend.weights.evict_file", side_effect=on_evict)):
                with ShardWarmer(True, workers=1, chunk_bytes=32 * KIB, reserve_bytes=128 * KIB,
                                 min_bytes=16 * KIB, available_fn=lambda: 640 * KIB) as warmer:
                    warmer.schedule(a, [(0, size)], current_bytes=0)
                    self.assertTrue(started_a.wait(timeout=2.0))
                    warmer.schedule(b, [(0, size)], current_bytes=size)
                    release_a.set()
                    warmer.finish_layer(a, evict=True)
                    # Wait for layer1 to complete before exiting context.
                    deadline = time.monotonic() + 2.0
                    while time.monotonic() < deadline:
                        with warmer._lock:
                            if warmer._active is None:
                                break
                        time.sleep(0.005)

            self.assertEqual(events, [("evict", "layer0.bin"), ("start", "layer1.bin", size)])

    def test_fadvise_lookahead_stays_within_budget_and_falls_back_on_oserror(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = Path(tmp) / "layer.bin"
            size = 256 * KIB
            a.write_bytes(b"\x03" * size)

            calls = []

            def fake_fadvise(fd, offset, length, advice):
                calls.append((offset, length, advice))

            with (patch.object(os, "posix_fadvise", fake_fadvise, create=True),
                  patch.object(os, "POSIX_FADV_SEQUENTIAL", 2, create=True),
                  patch.object(os, "POSIX_FADV_WILLNEED", 3, create=True)):
                with ShardWarmer(True, workers=1, chunk_bytes=16 * KIB, reserve_bytes=0,
                                 min_bytes=16 * KIB, available_fn=lambda: 128 * KIB) as warmer:
                    warmer.schedule(a, [(0, size)], current_bytes=0)
                    deadline = time.monotonic() + 2.0
                    while time.monotonic() < deadline:
                        with warmer._lock:
                            if warmer._active is None:
                                break
                        time.sleep(0.005)
            # Only the budgeted [0, 128 KiB) range may ever be advised.
            willneed = [(off, length) for off, length, adv in calls if adv == 3]
            self.assertTrue(willneed)
            for off, length in willneed:
                self.assertGreaterEqual(off, 0)
                self.assertGreater(length, 0)
                self.assertLessEqual(off + length, 128 * KIB)
            self.assertEqual(sum(length for _, length in willneed), 128 * KIB)

            # OSError from posix_fadvise must be swallowed without breaking reads.
            with (patch.object(os, "posix_fadvise", side_effect=OSError("unsupported"), create=True),
                  patch.object(os, "POSIX_FADV_SEQUENTIAL", 2, create=True),
                  patch.object(os, "POSIX_FADV_WILLNEED", 3, create=True)):
                with ShardWarmer(True, workers=1, chunk_bytes=16 * KIB, reserve_bytes=0,
                                 min_bytes=16 * KIB, available_fn=lambda: 128 * KIB) as warmer:
                    warmer.schedule(a, [(0, size)], current_bytes=0)
                    deadline = time.monotonic() + 2.0
                    while time.monotonic() < deadline:
                        with warmer._lock:
                            if warmer._active is None:
                                break
                        time.sleep(0.005)


class CoalescedStagingAndBankReaderTest(unittest.TestCase):
    def test_pinned_staging_coalesces_multiple_tensors_into_single_transfer(self):
        stage = PinnedStaging()
        g_w = torch.randint(-127, 128, (4, 32, 64), dtype=torch.int8)
        g_s = torch.ones((4, 32, 4), dtype=torch.float8_e4m3fn)
        g_s2 = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32)
        d_w = torch.randint(0, 255, (4, 16, 64), dtype=torch.uint8)
        d_s = torch.randn((4, 16), dtype=torch.bfloat16)
        empty = torch.empty((0, 4), dtype=torch.float32)
        groups = ([g_w, g_s, g_s2, empty], [d_w, d_s])

        transfer_calls = []
        orig_to = torch.Tensor.to

        def spy_to(self_t, *args, **kwargs):
            if kwargs.get("non_blocking"):
                transfer_calls.append(self_t.nbytes)
            return orig_to(self_t, *args, **kwargs)

        stream = Mock()
        real_empty = torch.empty

        def fake_pinned_empty(*args, **kwargs):
            kwargs.pop("pin_memory", None)
            return real_empty(*args, **kwargs)

        with (patch("torch.empty", side_effect=fake_pinned_empty),
              patch.object(torch.Tensor, "to", spy_to),
              patch("torch.cuda.device"), patch("torch.cuda.stream")):
            out, ready = stage.stage_to(groups, torch.device("cpu"), stream)

        self.assertIs(ready, stream.record_event.return_value)
        # All 5 non-empty CPU tensors must be moved in ONE single non-blocking slab transfer.
        self.assertEqual(len(transfer_calls), 1)
        for out_group, exp_group in zip(out, groups):
            self.assertEqual(len(out_group), len(exp_group))
            for actual, expected in zip(out_group, exp_group):
                self.assertEqual(actual.dtype, expected.dtype)
                self.assertEqual(actual.shape, expected.shape)
                if expected.numel():
                    torch.testing.assert_close(actual.float(), expected.float(), rtol=0, atol=0)
                    # Every staged view starts on a 256-byte aligned boundary.
                    self.assertEqual((actual.storage_offset() * actual.element_size()) % 256, 0)
        stage.clear()

    def test_pin_failure_inside_staging_pool_does_not_deadlock(self):
        stage = PinnedStaging()
        groups = ([torch.tensor([[3, 4]], dtype=torch.int8)], [torch.tensor([2.5])])
        stream = Mock()
        with (patch("torch.empty", side_effect=RuntimeError("no pinned ram")),
              patch("torch.cuda.device"), patch("torch.cuda.stream"),
              self.assertLogs("backend.weights", level="WARNING")):
            fut = stage._get_pool().submit(stage.stage_to, groups, torch.device("cpu"), stream)
            out, _ = fut.result(timeout=2.0)
        torch.testing.assert_close(out[0][0], groups[0][0])
        stage.clear()

    def test_bank_reader_reuses_pool_and_drains_pending_on_early_cancellation(self):
        handle = Mock()
        w = torch.randn((8, 16, 16), dtype=torch.bfloat16)
        handle.keys.return_value = ["bank"]
        handle.get_tensor.return_value = w
        gate = Matrix(handle, "bank", w.shape)
        down = Matrix(handle, "bank", w.shape)

        staging = PinnedStaging()
        fake_stream = Mock()
        fake_consumer = Mock()
        calls = [0]
        second_started = threading.Event()
        second_finished = threading.Event()

        def slow_stage(groups, device, stream):
            calls[0] += 1
            n = calls[0]
            if n == 2:
                second_started.set()
                time.sleep(0.05)
                second_finished.set()
            out = tuple([t.clone() for t in g] for g in groups)
            return out, Mock()

        with (patch("backend.weights._copy_stream", return_value=fake_stream),
              patch("torch.cuda.current_stream", return_value=fake_consumer),
              patch.object(torch.Tensor, "record_stream", lambda self, s: None)):
            # Reuse the same worker pool across two consecutive BankReader contexts.
            with BankReader(gate, down, "cpu", True, staging=staging) as r1:
                r1.stream = fake_stream
                r1.pool = staging._get_pool()
                pool1 = r1.pool
            with BankReader(gate, down, "cpu", True, staging=staging) as r2:
                r2.stream = fake_stream
                r2.pool = staging._get_pool()
                self.assertIs(r2.pool, pool1)

            # Early cancellation while span 1 is in flight must wait for span 1 before __exit__ returns.
            with patch.object(staging, "stage_to", side_effect=slow_stage):
                with BankReader(gate, down, "cpu", True, staging=staging) as reader:
                    reader.stream = fake_stream
                    reader.pool = staging._get_pool()
                    for _ in reader.batches([(0, 2), (2, 4), (4, 6)]):
                        self.assertTrue(second_started.wait(timeout=2.0))
                        # Break while span (2, 4) is actively running on the background thread.
                        break
                # By the time __exit__ returns, the in-flight background _stage MUST have completed.
                self.assertTrue(second_finished.is_set())
        staging.clear()
        self.assertIsNone(staging._pool)


if __name__ == "__main__":
    unittest.main()
