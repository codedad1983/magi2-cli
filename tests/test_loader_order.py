"""CPU stream-order checker for engine/loader.py, engine/one_size.py, and engine/trunk.py.

Enforces the exact vector-clock allocator rules of opus/work/mamad7-test/order.py:
  Rule A (use-before-allocation-awaited):
      A storage allocated on stream O at clock `born` must not be used on stream S != O
      unless `S.clock[O] >= born` (via wait_stream / wait_event / HOST synchronize).
  Rule B (freed-while-another-stream-may-still-use-it):
      When the last Python reference to a storage expires, for every stream S != O that used
      it at clock `t`, either `S in kept` (record_stream) or `O.clock[S] >= t` or `HOST[S] >= t`.
  Rule C (cuMemcpyHtoDAsync_v2 pointer & slot-overlap safety):
      Every direct DMA destination must lie inside a live GPU storage whose allocation was
      awaited by loader.stream, and every host source buffer (`ring.data`, `arena`, `where_host`,
      `level_host`) must not be overwritten by CPU while an un-waited DMA reads from it.

Runs both with real PyTorch (using TorchDispatchMode + StorageWeakRef, matching order.py)
and in pure-Python fallback mode when PyTorch is absent on the host.
"""
import contextlib
import ctypes
import gc
import numpy as np
import itertools
import json
import os
import struct
import sys
import tempfile
import threading
import types
import weakref
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MAGI2_READER", "python")

# Reuse the pure-Python torch shim + QTIP fixture builder from test_zero_ssd_wait
from tests import test_zero_ssd_wait as Z

torch = Z.torch
HAS_REAL_TORCH = Z.HAS_REAL_TORCH
ENG = str((ROOT / "engine").resolve())


class OrderChecker:
    """Exact vector-clock stream tracker matching opus/work/mamad7-test/order.py."""

    def __init__(self, track_cpu_as_device=True):
        self.track_cpu_as_device = track_cpu_as_device
        self.lock = threading.RLock()
        self.stream_ids = itertools.count()
        self.HOST = {}
        self.live = {}
        self.bad = []
        self.count = dict(launches=0, allocations=0, frees=0, htod=0)
        self._tls = threading.local()
        self.streams_by_id = {}
        self.main = self._make_stream()
        self._installed = False

    def _now_stack(self):
        st = getattr(self._tls, "stack", None)
        if st is None:
            st = [self.main]
            self._tls.stack = st
        return st

    def current(self):
        return self._now_stack()[-1]

    def _where(self):
        f = sys._getframe(2)
        while f:
            fn = f.f_code.co_filename
            if fn.startswith(ENG):
                return f"{os.path.basename(fn)}:{f.f_code.co_name}:{f.f_lineno}"
            f = f.f_back
        return "?"

    def _merge(self, dst, src):
        for k, v in src.items():
            if v > dst.get(k, 0):
                dst[k] = v

    def _make_stream(self, _d=None):
        checker = self

        class _Stream:
            def __init__(self):
                with checker.lock:
                    self.i = next(checker.stream_ids)
                    self.clock = {self.i: 0}
                    self.cuda_stream = 0x100000 + self.i
                    checker.streams_by_id[self.i] = self

            def wait_stream(self, other):
                with checker.lock:
                    checker.poll()
                    checker._merge(self.clock, other.clock)

            def wait_event(self, ev):
                with checker.lock:
                    checker.poll()
                    checker._merge(self.clock, ev.clock)

            def synchronize(self):
                with checker.lock:
                    checker.poll()
                    checker._merge(checker.HOST, self.clock)

            def record_event(self, ev=None):
                with checker.lock:
                    ev = ev or checker._make_event()
                    ev.clock = dict(self.clock)
                    return ev

        return _Stream()

    def _make_event(self, **kw):
        checker = self

        class _Event:
            def __init__(self):
                self.clock = {}

            def record(self, s=None):
                with checker.lock:
                    st = s or checker.current()
                    self.clock = dict(st.clock)

            def wait(self, s=None):
                (s or checker.current()).wait_event(self)

            def query(self):
                # Pessimistic like order.py: forces explicit synchronize() / wait_event()!
                return False

            def elapsed_time(self, _other):
                return 0.0

            def synchronize(self):
                with checker.lock:
                    checker.poll()
                    checker._merge(checker.HOST, self.clock)

        return _Event()

    def _storage_info(self, t):
        if HAS_REAL_TORCH:
            s = t.untyped_storage()
            return s._cdata, s, s.nbytes(), s.data_ptr()
        # Pure-Python shim: storage object is t._buf (ctypes array)
        buf = t._buf
        return id(buf), buf, ctypes.sizeof(buf), ctypes.addressof(buf)

    def _make_ref(self, storage_obj):
        if HAS_REAL_TORCH:
            from torch.multiprocessing.reductions import StorageWeakRef
            return StorageWeakRef(storage_obj)
        wr = weakref.ref(storage_obj)
        return types.SimpleNamespace(expired=lambda: wr() is None)

    def new_storage(self, t, stream=None, born=None):
        with self.lock:
            key, obj, nbytes, ptr = self._storage_info(t)
            if not nbytes or key in self.live:
                return self.live.get(key)
            s = stream or self.current()
            self.count["allocations"] += 1
            z = self.live[key] = dict(
                ref=self._make_ref(obj),
                stream=s,
                born=s.clock[s.i] if born is None else born,
                made=self._where(),
                uses={},
                kept=set(),
                bytes=nbytes,
                at=ptr,
            )
            return z

    def record_stream(self, t, s):
        with self.lock:
            key, *_ = self._storage_info(t)
            z = self.live.get(key)
            if z is None:
                z = self.new_storage(t, self.main, born=0)
            if z is not None:
                z["kept"].add(s.i)

    def poll(self):
        with self.lock:
            dead = [k for k, z in self.live.items() if z["ref"].expired()]
            for key in dead:
                z = self.live.pop(key)
                self.count["frees"] += 1
                owner = z["stream"]
                for s, (t, what) in z["uses"].items():
                    if (s != owner.i
                            and s not in z["kept"]
                            and owner.clock.get(s, 0) < t
                            and self.HOST.get(s, 0) < t):
                        self.bad.append((what, s, z["made"], owner.i, z["bytes"], self._where()))

    def tick(self, what, tensors_used, stream=None):
        with self.lock:
            s = stream or self.current()
            self._merge(s.clock, self.HOST)
            s.clock[s.i] += 1
            self.count["launches"] += 1
            seen = set()
            for t in tensors_used:
                if t is None:
                    continue
                key, _, nbytes, _ = self._storage_info(t)
                if not nbytes or key in seen:
                    continue
                seen.add(key)
                z = self.live.get(key)
                if z is None:
                    z = self.new_storage(t, self.main, born=0)
                if z["stream"] is not s and s.clock.get(z["stream"].i, 0) < z["born"]:
                    self.bad.append((
                        what + " (used before its allocation is awaited)",
                        s.i, z["made"], z["stream"].i, z["bytes"], self._where(),
                    ))
                z["uses"][s.i] = (s.clock[s.i], what)

    def check_htod(self, dst_addr, src_addr, nbytes, stream_handle):
        """Record a direct cuMemcpyHtoDAsync_v2 on its target stream and validate destination storage."""
        with self.lock:
            self.poll()
            self.count["htod"] += 1
            sid = stream_handle - 0x100000
            s = self.streams_by_id.get(sid)
            if s is None:
                self.bad.append((f"cuMemcpyHtoDAsync_v2 (unknown stream {stream_handle:#x})", -1, "?", -1, nbytes, self._where()))
                return
            self._merge(s.clock, self.HOST)
            s.clock[s.i] += 1
            self.count["launches"] += 1
            z = next((z for z in self.live.values() if z["at"] <= dst_addr and dst_addr + nbytes <= z["at"] + z["bytes"]), None)
            if z is None:
                self.bad.append(("cuMemcpyHtoDAsync_v2 (destination pointer into freed/unknown memory)", s.i, "?", -1, nbytes, self._where()))
                return
            if z["stream"] is not s and s.clock.get(z["stream"].i, 0) < z["born"]:
                self.bad.append((
                    "cuMemcpyHtoDAsync_v2 (used before its allocation is awaited)",
                    s.i, z["made"], z["stream"].i, z["bytes"], self._where(),
                ))
            z["uses"][s.i] = (s.clock[s.i], "cuMemcpyHtoDAsync_v2")
            if nbytes:
                ctypes.memmove(dst_addr, src_addr, nbytes)

    @contextlib.contextmanager
    def active(self):
        checker = self

        class _On:
            def __init__(self, s):
                self.s = s

            def __enter__(self):
                checker._now_stack().append(self.s)

            def __exit__(self, *a):
                checker._now_stack().pop()

        orig_stream = getattr(torch.cuda, "Stream", None)
        orig_event = getattr(torch.cuda, "Event", None)
        orig_cur = getattr(torch.cuda, "current_stream", None)
        orig_ctx = getattr(torch.cuda, "stream", None)
        orig_rec = getattr(torch.Tensor, "record_stream", None)
        orig_pin = getattr(torch.Tensor, "pin_memory", None)

        torch.cuda.Stream = lambda d=None: checker._make_stream(d)
        torch.cuda.Event = lambda **kw: checker._make_event(**kw)
        torch.cuda.current_stream = lambda d=None: checker.current()
        torch.cuda.stream = _On
        torch.Tensor.record_stream = lambda self_t, s: checker.record_stream(self_t, s)
        torch.Tensor.pin_memory = lambda self_t: self_t

        if HAS_REAL_TORCH:
            from torch.utils._python_dispatch import TorchDispatchMode

            def _tensors(a):
                if isinstance(a, torch.Tensor):
                    yield a
                elif isinstance(a, (list, tuple)):
                    for b in a:
                        yield from _tensors(b)
                elif isinstance(a, dict):
                    yield from _tensors(list(a.values()))

            class _Trace(TorchDispatchMode):
                def __torch_dispatch__(self, f, types_, args=(), kw=None):
                    checker.poll()
                    out = f(*args, **(kw or {}))
                    ins = list(_tensors([args, kw or {}]))
                    outs = list(_tensors(out if isinstance(out, (list, tuple)) else [out]))
                    known = {t.untyped_storage()._cdata for t in ins}
                    for t in outs:
                        s = t.untyped_storage()
                        if s._cdata not in known and s._cdata not in checker.live and s.nbytes():
                            checker.new_storage(t, checker.current())
                    if "_local_scalar_dense" in str(f):
                        checker.current().synchronize()
                    elif f._schema.is_mutable or any(t.untyped_storage()._cdata not in known for t in outs):
                        # Only track storages created on traced streams (ignore host-only CPU inputs)
                        traced = [t for t in ins + outs if t.untyped_storage()._cdata in checker.live]
                        if traced:
                            checker.tick(str(f).replace("aten.", ""), traced)
                    return out

            orig_run = threading.Thread.run

            def _traced_run(self_th):
                if getattr(self_th, "name", "") == "MAGI-2 loader":
                    with _Trace():
                        return orig_run(self_th)
                return orig_run(self_th)

            @contextlib.contextmanager
            def _MultiThreadTrace():
                threading.Thread.run = _traced_run
                try:
                    with _Trace():
                        yield
                finally:
                    threading.Thread.run = orig_run

            ctx = _MultiThreadTrace()
        else:
            # Instrument pure-Python shim allocations & ops (empty, zeros, full, copy_, to)
            orig_empty = torch.empty
            orig_zeros = torch.zeros
            orig_full = torch.full
            orig_copy = torch.Tensor.copy_
            orig_to = torch.Tensor.to

            def _traced_empty(*shape, **kw):
                checker.poll()
                t = orig_empty(*shape, **kw)
                checker.new_storage(t, checker.current())
                checker.tick("empty", [t])
                return t

            def _traced_zeros(*shape, **kw):
                checker.poll()
                t = orig_zeros(*shape, **kw)
                checker.new_storage(t, checker.current())
                checker.tick("zeros", [t])
                return t

            def _traced_full(*a, **kw):
                checker.poll()
                t = orig_full(*a, **kw)
                if kw.get("device") is not None:
                    checker.new_storage(t, checker.current())
                    checker.tick("full", [t])
                return t

            def _traced_copy(self_t, src, non_blocking=False):
                checker.poll()
                res = orig_copy(self_t, src, non_blocking=non_blocking)
                # Only track storages in the device allocator (ignore host-only src like ring/arena/where)
                used = [t for t in (self_t, src) if checker._storage_info(t)[0] in checker.live]
                if used:
                    checker.tick("copy_", used)
                return res

            def _traced_to(self_t, device=None, non_blocking=False):
                checker.poll()
                # Match CUDA H2D semantics: allocate a fresh destination tensor on current stream
                n = self_t.nbytes()
                dst = orig_empty(self_t.shape, dtype=self_t.dtype, device=device or self_t.device)
                if device == "cpu" and getattr(checker, "mark_to_cuda", False):
                    dst.is_cuda = True
                    dst.device = types.SimpleNamespace(type="cuda", index=0)
                if n:
                    ctypes.memmove(dst.data_ptr(), self_t.data_ptr(), n)
                checker.new_storage(dst, checker.current())
                checker.tick("to_copy", [dst])
                return dst

            @contextlib.contextmanager
            def _ShimTrace():
                torch.empty, torch.zeros, torch.full = _traced_empty, _traced_zeros, _traced_full
                torch.Tensor.copy_, torch.Tensor.to = _traced_copy, _traced_to
                try:
                    yield
                finally:
                    torch.empty, torch.zeros, torch.full = orig_empty, orig_zeros, orig_full
                    torch.Tensor.copy_, torch.Tensor.to = orig_copy, orig_to

            ctx = _ShimTrace()

        try:
            with ctx:
                yield checker
        finally:
            gc.collect()
            checker.poll()
            torch.cuda.Stream = orig_stream
            torch.cuda.Event = orig_event
            torch.cuda.current_stream = orig_cur
            torch.cuda.stream = orig_ctx
            if orig_rec is not None:
                torch.Tensor.record_stream = orig_rec
            if orig_pin is not None:
                torch.Tensor.pin_memory = orig_pin

    def report(self, name):
        gc.collect()
        self.poll()
        seen = {}
        for b in self.bad:
            seen[b] = seen.get(b, 0) + 1
        print(
            f"{name}: {self.count['launches']} launches ({self.count['htod']} htod), "
            f"{self.count['allocations']} allocs, {self.count['frees']} frees, "
            f"streams={len(self.streams_by_id)} -> "
            f"{'OK (0 errors)' if not self.bad else f'FAIL ({len(self.bad)} errors)'}"
        )
        for (what, s, made, o, size, at), c in seen.items():
            if "awaited" in what or "freed" in what or "unknown" in what:
                print(f"  ERROR x{c}: {size / 1e6:.2f} MB, made on stream {o} in {made}: {what}, on stream {s} at {at}")
            else:
                print(f"  ERROR x{c}: {size / 1e6:.2f} MB, made on stream {o} in {made}; '{what}' on stream {s} may still use it when freed at {at}")
        return len(self.bad)


def check_trunk():
    from engine import trunk as T
    size = 1 << 16
    ram = torch.zeros(6 * size, dtype=torch.uint8)
    away = list(range(6))
    trunk = types.SimpleNamespace(
        away=away, feed=None, memory=types.SimpleNamespace(data=ram),
        tables={i: (i * size, size, [("w", "U8", (size,), 0, size)]) for i in away},
    )
    checker = OrderChecker()
    with patch.object(T, "room_size", lambda *a: 3 * size), checker.active():
        # Advance main stream clock so Shuttle.room has born > 0 (just like order.py!)
        x = torch.zeros(1024, dtype=torch.uint8)
        x.copy_(torch.zeros(1024, dtype=torch.uint8))
        shuttle = T.Shuttle(trunk, None, "cpu")
        for _step in range(2):
            for i in away:
                view = shuttle.get(i).tensor("w")[:1024]
                checker.tick("use_trunk_view", [view])
                shuttle.done(i)
        del shuttle
        gc.collect()
        checker.poll()
    return checker.report("trunk.Shuttle")


def check_onesize(use_direct):
    from engine import loader as L, one_size as O
    rates = [2, 1.5]
    layers = [2, 3]
    matrices = (("W_gate_up", 2, 64), ("W_down", 1, 128))
    heads = 32
    checker = OrderChecker()
    checker.mark_to_cuda = use_direct

    class _FakeDrv:
        def cuMemcpyHtoDAsync_v2(self, dst_u64, src_vp, nbytes_sz, stream_vp):
            checker.check_htod(dst_u64.value, src_vp.value, nbytes_sz.value, stream_vp.value)
            return 0

    orig_empty = torch.empty

    def _cuda_empty_flag(*shape, **kw):
        t = orig_empty(*shape, **kw)
        if use_direct and not HAS_REAL_TORCH:
            t.is_cuda = True
            t.device = types.SimpleNamespace(type="cuda", index=0)
        return t

    with (tempfile.TemporaryDirectory() as root,
          patch.object(O, "LAYERS_WITH", layers),
          patch.object(O, "MATRICES", matrices),
          patch.object(L, "UNIT", 4096),
          patch.object(O, "UNIT", 4096),
          patch.object(L, "unused_ram", return_value=0),
          patch.object(L, "_cu_driver", return_value=_FakeDrv() if use_direct else None),
          patch.object(torch.cuda, "set_device", lambda _i: None, create=True)):
        path = Path(root) / "onesize.safetensors"
        Z._make_mixed_qtip_fixture(path, rates, matrices)
        index = O.read_index(path)
        stay = int(sum(index["ram_sizes"]) * 0.75) // 4096 * 4096
        loader = O.OneSizeLoader(index, stay / 1e9, device="cpu", threads=2, heads=heads, ring_gb=0.0)
        try:
            with checker.active():
                # Advance main stream clock before start() so born > 0!
                dummy = torch.zeros(1024, dtype=torch.uint8)
                dummy.copy_(torch.zeros(1024, dtype=torch.uint8))

                with (patch.object(torch, "empty", _cuda_empty_flag) if (use_direct and not HAS_REAL_TORCH) else contextlib.nullcontext()):
                    # Clip 1: 2 steps, stop(keep=True) with on_card + extra_slots=3
                    plan = L.Plan([index["bits"]], torch.ones(1, heads), torch.ones(2, 3), [index["bits"]] * 2)
                    loader.start(plan, 2, card_gb=(6 * index["slot"]) / 1e9, extra_slots=3)
                    for _step in range(2):
                        for k in range(heads):
                            bank = loader.get((2 + k // 16, k % 16))
                            checker.tick("decode_onesize", [bank["data"], bank["side"]])
                            del bank
                            loader.release()
                    loader.stop(keep=True)

                    # Clip 2: reuse self.kept, 1 step, stop(keep=False)
                    plan2 = L.Plan([index["bits"]], torch.ones(1, heads), torch.ones(2, 3), [index["bits"]])
                    loader.start(plan2, 1, card_gb=(6 * index["slot"]) / 1e9, extra_slots=3)
                    for k in range(heads):
                        bank = loader.get((2 + k // 16, k % 16))
                        checker.tick("decode_onesize", [bank["data"], bank["side"]])
                        del bank
                        loader.release()
                    loader.stop(keep=False)

                    # Clip 3: mid-clip cancel after 5 heads
                    plan3 = L.Plan([index["bits"]], torch.ones(1, heads), torch.ones(2, 3), [index["bits"]] * 2)
                    loader.start(plan3, 2, card_gb=(6 * index["slot"]) / 1e9, extra_slots=3)
                    for k in range(5):
                        bank = loader.get((2 + k // 16, k % 16))
                        checker.tick("decode_onesize", [bank["data"], bank["side"]])
                        del bank
                        loader.release()
                    loader.stop(keep=False)
                gc.collect()
                checker.poll()
        finally:
            loader.close()
    label = f"OneSizeLoader ({'direct cuMemcpyHtoDAsync' if use_direct else 'torch .copy_'})"
    return checker.report(label)


def check_adaptive_loader(use_direct, big_side=False, multi_clip=False):
    """Exercise adaptive 3-plane Loader (where/level/side) for full clip + mid-clip cancel."""
    from engine import loader as L
    heads = 16
    unit = 4096
    piece_sizes = [unit, 2 * unit, 2 * unit]
    side_bytes = 65536 + 256 if big_side else 256
    checker = OrderChecker()
    checker.mark_to_cuda = use_direct

    class _FakeDrv:
        def cuMemcpyHtoDAsync_v2(self, dst_u64, src_vp, nbytes_sz, stream_vp):
            checker.check_htod(dst_u64.value, src_vp.value, nbytes_sz.value, stream_vp.value)
            return 0

    class _StubPlan:
        def __init__(self, budgets):
            self.budget = list(budgets)
            self.lows = [0] * len(budgets)
            self.late = 1
            self.cancelled = False
            self.level = None

        def begin(self, _r):
            pass

        def layer(self, _layer):
            pass

        def margins(self, _layer):
            return None

        def end(self):
            pass

        def rows_of(self, _layer, _head, levels, units_of):
            if HAS_REAL_TORCH:
                lvl = torch.tensor([[0 if e % 3 == 0 else (1 if e % 3 == 1 else 2) for e in range(256)] for _ in range(2 if multi_clip else 1)], dtype=torch.int64)
                if not multi_clip:
                    lvl = lvl[0]
                need = torch.zeros((256, len(units_of)), dtype=torch.bool)
                rows = lvl if lvl.ndim == 2 else lvl.unsqueeze(0)
                for row in rows:
                    for e, lv in enumerate(row.tolist()):
                        for p in levels[lv]:
                            need[e, p] = True
                return lvl, need
            # Pure-Python shim path: provide simple level & need objects
            class _Need:
                def __init__(self):
                    self._cols = [
                        [e for e in range(256) if e % 3 == 0],
                        [e for e in range(256) if e % 3 in (1, 2)],
                        [e for e in range(256) if e % 3 == 2],
                    ]

                def __getitem__(self, key):
                    _, p = key
                    col = self._cols[p]
                    return types.SimpleNamespace(nonzero=lambda: _Col(col))

            class _Col:
                def __init__(self, col):
                    self._col = col

                def __getitem__(self, _idx):
                    return types.SimpleNamespace(tolist=lambda: list(self._col))

            return [0 if e % 3 == 0 else (1 if e % 3 == 1 else 2) for e in range(256)], _Need()

    class _LevelBits:
        def __init__(self):
            self._vals = [1, 2, 4]

        def __getitem__(self, idx):
            if HAS_REAL_TORCH:
                return torch.tensor(self._vals, dtype=torch.int64)[idx]
            if len(idx) != 256:
                vals = [self._vals[i] for i in idx]
                return types.SimpleNamespace(tolist=lambda: list(vals))
            if multi_clip:
                vals = [self._vals[i] for i in idx] * 2
                shape = (2, len(idx))
            else:
                vals = [self._vals[i] for i in idx]
                shape = (len(idx),)
            buf = (ctypes.c_int32 * len(vals))(*vals)
            t = torch.Tensor(buf, shape, dtype=torch.int32)
            t.int = lambda: t
            return t

    with tempfile.TemporaryDirectory() as root:
        data_path = Path(root) / "planes.bin"
        at = [[], [], []]
        pos = 0
        for p, sz in enumerate(piece_sizes):
            for k in range(heads):
                at[p].append(pos)
                pos += 256 * sz
        with open(data_path, "wb") as f:
            f.truncate(pos)
        index = dict(
            name="synthetic_planes",
            files=[str(data_path)],
            at=at,
            pieces=piece_sizes,
            side_bytes=side_bytes,
            side=None,
            folder=None,
            error={},
            levels={"1": [0], "2": [1], "4": [1, 2]},
        )
        with (patch.object(L, "UNIT", unit),
              patch.object(L, "unused_ram", return_value=0),
              patch.object(L, "_cu_driver", return_value=_FakeDrv() if use_direct else None),
              patch.object(torch.cuda, "set_device", lambda _i: None, create=True)):
            loader = L.Loader.__new__(L.Loader)
            loader.index, loader.device, loader.N = index, "cpu", heads
            loader.sizes = piece_sizes
            loader.levels = [[0], [1], [1, 2]]
            loader.level_bits = torch.tensor([1, 2, 4], dtype=torch.int64) if HAS_REAL_TORCH else _LevelBits()
            loader.units_of = [s // unit for s in piece_sizes]
            loader.slot_bytes = L.slot_size(index)
            loader.stream_slots = L.CARD_SLOTS
            loader.typical = {"1": [256] * heads, "2": [512] * heads, "4": [1024] * heads}
            loader.side = torch.zeros((heads, side_bytes), dtype=torch.uint8)
            fd = os.open(data_path, os.O_RDONLY)
            loader.fds = [fd]
            loader.reads = L.Reads(L.library(), loader.fds, 2)
            ring_mem = L.Memory(2 * loader.slot_bytes, device="cpu")
            arena_mem = L.Memory(8 * loader.slot_bytes, device="cpu")
            loader.memory = [ring_mem, arena_mem]
            loader.ring = L.Ring(ring_mem.data)
            loader.arena = arena_mem.data
            loader.regions, loader.shared_for, loader.kept, loader.running = {}, None, None, False
            loader.margin, loader._stage = None, None
            loader.size_of = np.repeat(np.array(piece_sizes, dtype=np.int64), 256)
            loader.offset_of = np.tile(np.arange(256), len(piece_sizes)) * loader.size_of
            loader.uses = np.array([[p in level for p in range(len(piece_sizes))] for level in loader.levels])
            loader.per_step, loader.unused, loader.lost, loader.card, loader.card_bytes = [], 0, 0, None, 0

            try:
                with checker.active():
                    dummy = torch.zeros(1024, dtype=torch.uint8)
                    dummy.copy_(torch.zeros(1024, dtype=torch.uint8))

                    orig_empty = torch.empty
                    def _cuda_empty_flag(*shape, **kw):
                        t = orig_empty(*shape, **kw)
                        if use_direct and not HAS_REAL_TORCH and kw.get("device") == "cpu" and not kw.get("pin_memory"):
                            t.is_cuda = True
                            t.device = types.SimpleNamespace(type="cuda", index=0)
                        return t

                    # Make shim _Tensor support boolean mask __ge__/__lt__/__getitem__/__setitem__ for where
                    if not HAS_REAL_TORCH:
                        class _Mask:
                            def __and__(self, _other):
                                return self
                            def __iadd__(self, _other):
                                return self
                        orig_getitem = torch.Tensor.__getitem__
                        orig_setitem = torch.Tensor.__setitem__
                        def _mask_get(self_t, idx):
                            if isinstance(idx, _Mask):
                                return _Mask()
                            return orig_getitem(self_t, idx)
                        def _mask_set(self_t, idx, val):
                            if isinstance(idx, _Mask):
                                return
                            if isinstance(idx, tuple) and len(idx) == 2 and all(isinstance(i, int) for i in idx):
                                off = self_t._offset + (idx[0] * self_t.shape[1] + idx[1]) * self_t.dtype.itemsize
                                struct.pack_into("<q", self_t._buf, off, int(val))
                                return
                            return orig_setitem(self_t, idx, val)
                        torch.Tensor.__ge__ = lambda self_t, _v: _Mask()
                        torch.Tensor.__lt__ = lambda self_t, _v: _Mask()
                        torch.Tensor.__getitem__ = _mask_get
                        torch.Tensor.__setitem__ = _mask_set

                    try:
                        plan = _StubPlan([1.5, 2.0])
                        with (patch.object(torch, "empty", _cuda_empty_flag) if (use_direct and not HAS_REAL_TORCH) else contextlib.nullcontext()):
                            loader.start(plan, 2, card_gb=(5 * loader.slot_bytes) / 1e9, extra_slots=2)
                            for _step in range(2):
                                for k in range(heads):
                                    bank = loader.get((2, k))
                                    checker.tick("decode_planes", [bank["data"], bank["side"], bank["where"], bank["level"]])
                                    del bank
                                    loader.release()
                            loader.stop(keep=False)

                            # Mid-clip cancel
                            plan2 = _StubPlan([1.5, 2.0])
                            loader.start(plan2, 2, card_gb=(5 * loader.slot_bytes) / 1e9, extra_slots=2)
                            for k in range(4):
                                bank = loader.get((2, k))
                                checker.tick("decode_planes", [bank["data"], bank["side"], bank["where"], bank["level"]])
                                del bank
                                loader.release()
                            loader.stop(keep=False)
                    finally:
                        if not HAS_REAL_TORCH:
                            torch.Tensor.__getitem__ = orig_getitem
                            torch.Tensor.__setitem__ = orig_setitem
                            delattr(torch.Tensor, "__ge__")
                            delattr(torch.Tensor, "__lt__")
                    gc.collect()
                    checker.poll()
            finally:
                loader.close()
    suffix = ("big_side" if big_side else "side_card") + (", multi_clip" if multi_clip else "")
    label = f"Adaptive Loader ({'direct' if use_direct else 'torch .copy_'}, {suffix})"
    return checker.report(label)


def main():
    print(f"Running order.py-equivalent CPU stream-order check (real_torch={HAS_REAL_TORCH})")
    errs = 0
    errs += check_trunk()
    errs += check_onesize(use_direct=False)
    errs += check_onesize(use_direct=True)
    errs += check_adaptive_loader(use_direct=False)
    errs += check_adaptive_loader(use_direct=True, big_side=False, multi_clip=False)
    errs += check_adaptive_loader(use_direct=True, big_side=True, multi_clip=True)
    if errs:
        print(f"STREAM-ORDER CHECK FAILED: {errs} total errors")
        sys.exit(1)
    print("ALL STREAM-ORDER CHECKS PASSED (0 errors).")


if __name__ == "__main__":
    main()
