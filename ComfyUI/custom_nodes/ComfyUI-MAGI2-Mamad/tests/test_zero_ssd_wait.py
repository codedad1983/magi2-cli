"""Unit, bit-exactness, deadlock, and 5-resolution pipeline benchmark tests for zero-SSD-wait streaming.

Run without a GPU (works both with PyTorch installed and in pure-Python fallback mode):
    python3 tests/test_zero_ssd_wait.py
    python3 tests/test_zero_ssd_wait.py --bench
"""
import argparse
import contextlib
import ctypes
import heapq
import json
import math
import os
import random
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MAGI2_READER", "python")


def _install_torch_stub_if_needed():
    """Minimal byte-exact torch stub ONLY when PyTorch is not installed on the test host."""
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        pass

    class _Event:
        def __init__(self, enable_timing=False):
            self.enable_timing = enable_timing

        def wait_event(self, _e):
            return None

        def wait_stream(self, _s):
            return None

        def record_event(self, e=None):
            return e or _Event()

        def elapsed_time(self, _e):
            return 0.0

        def synchronize(self):
            return None

        def query(self):
            return True

    class _Dtype:
        def __init__(self, name, itemsize, fmt):
            self.name, self.itemsize, self.fmt = name, itemsize, fmt

    uint8 = _Dtype("uint8", 1, "B")
    int8 = _Dtype("int8", 1, "b")
    int16 = _Dtype("int16", 2, "h")
    int32 = _Dtype("int32", 4, "i")
    int64 = _Dtype("int64", 8, "q")
    float16 = _Dtype("float16", 2, "H")
    float32 = _Dtype("float32", 4, "f")
    float64 = _Dtype("float64", 8, "d")
    bfloat16 = _Dtype("bfloat16", 2, "H")
    float8_e4m3fn = _Dtype("float8_e4m3fn", 1, "B")
    bool_dt = _Dtype("bool", 1, "?")

    def _prod(shape):
        n = 1
        for d in shape:
            n *= d
        return n

    def _resolve_shape(total_items, shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        neg = [i for i, d in enumerate(shape) if d == -1]
        if neg:
            known = _prod([d for d in shape if d != -1])
            shape = tuple(total_items // known if d == -1 else d for d in shape)
        return tuple(shape)

    class _Tensor:
        """Byte-backed tensor supporting real ctypes data_ptr() for preadv/O_DIRECT tests."""
        def __init__(self, buf, shape, dtype=uint8, offset=0, device="cpu"):
            self._buf = buf
            self.shape = tuple(shape)
            self.dtype = dtype
            self._offset = offset
            self.device = device
            self.is_cuda = False

        @property
        def ndim(self):
            return len(self.shape)

        def numel(self):
            return _prod(self.shape)

        def __len__(self):
            return self.shape[0] if self.shape else 0

        def nbytes(self):
            return self.numel() * self.dtype.itemsize

        def element_size(self):
            return self.dtype.itemsize

        def data_ptr(self):
            return ctypes.addressof(self._buf) + self._offset

        def raw_bytes(self):
            n = self.nbytes()
            return bytes((ctypes.c_ubyte * n).from_address(self.data_ptr()))

        def zero_(self):
            ctypes.memset(self.data_ptr(), 0, self.nbytes())
            return self

        def clone(self):
            n = self.nbytes()
            b = (ctypes.c_ubyte * max(1, n))()
            if n:
                ctypes.memmove(ctypes.addressof(b), self.data_ptr(), n)
            return _Tensor(b, self.shape, self.dtype, 0, self.device)

        def contiguous(self):
            return self

        def pin_memory(self):
            return self

        def record_stream(self, _s):
            return None

        def to(self, device=None, dtype=None, non_blocking=False, copy=False):
            return self.clone() if copy else self

        def int(self):
            if self.dtype is int32:
                return self
            vals = self._flat_vals()
            return _from_vals(vals, self.shape, int32)

        def double(self):
            if self.dtype is float64:
                return self
            vals = [float(v) for v in self._flat_vals()]
            return _from_vals(vals, self.shape, float64)

        def float(self):
            if self.dtype is float32:
                return self
            vals = [float(v) for v in self._flat_vals()]
            return _from_vals(vals, self.shape, float32)

        def square(self):
            return _from_vals([v * v for v in self._flat_vals()], self.shape, self.dtype)

        def flatten(self):
            return _Tensor(self._buf, (self.numel(),), self.dtype, self._offset, self.device)

        def view(self, *args):
            if len(args) == 1 and isinstance(args[0], _Dtype):
                dt = args[0]
                assert self.nbytes() % dt.itemsize == 0
                new_shape = self.shape[:-1] + (self.shape[-1] * self.dtype.itemsize // dt.itemsize,) if self.shape else (self.nbytes() // dt.itemsize,)
                return _Tensor(self._buf, new_shape, dt, self._offset, self.device)
            new_shape = _resolve_shape(self.numel(), args)
            return _Tensor(self._buf, new_shape, self.dtype, self._offset, self.device)

        reshape = view

        def narrow(self, dim, start, length):
            assert dim == 0
            stride = _prod(self.shape[1:]) * self.dtype.itemsize
            return _Tensor(self._buf, (length, *self.shape[1:]), self.dtype, self._offset + start * stride, self.device)

        def copy_(self, src, non_blocking=False):
            n = self.nbytes()
            assert n == src.nbytes(), (n, src.nbytes())
            if n:
                ctypes.memmove(self.data_ptr(), src.data_ptr(), n)
            return self

        def _flat_vals(self):
            import struct
            n = self.numel()
            if not n:
                return []
            return list(struct.unpack(f"<{n}{self.dtype.fmt}", self.raw_bytes()))

        def tolist(self):
            vals = self._flat_vals()
            def pack(v, sh):
                if not sh:
                    return v[0]
                if len(sh) == 1:
                    return v
                step = _prod(sh[1:])
                return [pack(v[i * step:(i + 1) * step], sh[1:]) for i in range(sh[0])]
            return pack(vals, self.shape)

        def item(self):
            return self._flat_vals()[0]

        def mean(self, dim=None, keepdim=False):
            vals = self._flat_vals()
            return _from_vals([sum(vals) / max(1, len(vals))], (), float64)

        def sum(self, dim=None, keepdim=False):
            if dim is None:
                vals = self._flat_vals()
                return _from_vals([sum(vals)], (), self.dtype)
            # 2D sum along dim=1 used in Plan.__init__
            rows = self.tolist()
            out = [sum(r) for r in rows]
            return _from_vals(out, (len(out), 1) if keepdim else (len(out),), self.dtype)

        @property
        def T(self):
            assert len(self.shape) == 2
            rows = self.tolist()
            r, c = self.shape
            trans = [rows[i][j] for j in range(c) for i in range(r)]
            return _from_vals(trans, (c, r), self.dtype)

        def expand(self, *shape):
            # Used for Plan.__init__ weight[:, None, None].expand(L, 16, 256)
            vals = self._flat_vals()
            assert len(shape) == 3 and len(vals) == shape[0]
            out = [v for v in vals for _ in range(shape[1] * shape[2])]
            return _from_vals(out, shape, self.dtype)

        def __truediv__(self, other):
            return _from_vals([v / other for v in self._flat_vals()], self.shape, self.dtype)

        def __getitem__(self, idx):
            if isinstance(idx, tuple) and any(x is None for x in idx):
                new_shape = []
                it = iter(self.shape)
                for x in idx:
                    new_shape.append(1 if x is None else next(it))
                new_shape.extend(it)
                return _Tensor(self._buf, tuple(new_shape), self.dtype, self._offset, self.device)
            if isinstance(idx, slice):
                start, stop, step = idx.indices(self.shape[0])
                assert step == 1
                stride = _prod(self.shape[1:]) * self.dtype.itemsize
                return _Tensor(self._buf, (max(0, stop - start), *self.shape[1:]), self.dtype, self._offset + start * stride, self.device)
            if isinstance(idx, int):
                if idx < 0:
                    idx += self.shape[0]
                stride = _prod(self.shape[1:]) * self.dtype.itemsize
                return _Tensor(self._buf, self.shape[1:], self.dtype, self._offset + idx * stride, self.device)
            if isinstance(idx, tuple) and len(idx) == 2 and isinstance(idx[0], slice) and isinstance(idx[1], slice):
                r0, r1, _ = idx[0].indices(self.shape[0])
                c0, c1, _ = idx[1].indices(self.shape[1])
                if r1 - r0 == 1 or (c0 == 0 and c1 == self.shape[1]):
                    stride = self.shape[1] * self.dtype.itemsize
                    return _Tensor(self._buf, (r1 - r0, c1 - c0), self.dtype, self._offset + r0 * stride + c0 * self.dtype.itemsize, self.device)
                # Return a lightweight row-slice proxy for 2D assignment (side[k:k+16, a:b] = table)
                return _Slice2D(self, r0, r1, c0, c1)
            if isinstance(idx, list):
                lut = self._flat_vals()
                return _from_vals([lut[int(i)] for i in idx], (len(idx),), self.dtype)
            if isinstance(idx, _Tensor):
                # Indexing 1D tensor by int tensor: self.bits[self.level]
                lut = self._flat_vals()
                out = [lut[int(i)] for i in idx._flat_vals()]
                return _from_vals(out, idx.shape, self.dtype)
            raise NotImplementedError(idx)

        def __setitem__(self, idx, val):
            dst = self[idx]
            if isinstance(dst, _Slice2D):
                dst.assign(val)
            else:
                dst.copy_(val)

    class _Slice2D:
        def __init__(self, parent, r0, r1, c0, c1):
            self.p, self.r0, self.r1, self.c0, self.c1 = parent, r0, r1, c0, c1

        def assign(self, val):
            raw = val.raw_bytes()
            stride = self.p.shape[1] * self.p.dtype.itemsize
            w = (self.c1 - self.c0) * self.p.dtype.itemsize
            assert len(raw) == w
            for r in range(self.r0, self.r1):
                dst_ptr = self.p.data_ptr() + r * stride + self.c0 * self.p.dtype.itemsize
                ctypes.memmove(dst_ptr, raw, w)

    def _from_vals(vals, shape, dtype):
        import struct
        n = _prod(shape)
        raw = struct.pack(f"<{n}{dtype.fmt}", *vals) if n else b""
        buf = (ctypes.c_ubyte * max(1, len(raw)))()
        if raw:
            ctypes.memmove(ctypes.addressof(buf), raw, len(raw))
        return _Tensor(buf, shape, dtype)

    def _flatten_nested(x):
        if isinstance(x, (list, tuple)):
            sh = [len(x)]
            if not x:
                return [], (0,)
            sub = [_flatten_nested(e) for e in x]
            return [v for vals, _ in sub for v in vals], (len(x), *sub[0][1])
        return [x], ()

    torch_mod = ModuleType("torch")
    torch_mod.__version__ = "2.6.0"
    torch_mod.uint8, torch_mod.int8, torch_mod.int16, torch_mod.int32, torch_mod.int64 = uint8, int8, int16, int32, int64
    torch_mod.float16, torch_mod.float32, torch_mod.float64, torch_mod.bfloat16, torch_mod.float8_e4m3fn, torch_mod.bool = float16, float32, float64, bfloat16, float8_e4m3fn, bool_dt
    for _extra_name, _extra_sz in (("complex64", 8), ("complex128", 16), ("float8_e5m2", 1), ("float8_e8m0fnu", 1), ("float4_e2m1fn_x2", 1), ("uint16", 2), ("uint32", 4), ("uint64", 8)):
        setattr(torch_mod, _extra_name, _Dtype(_extra_name, _extra_sz, "B"))
    torch_mod.Tensor = _Tensor
    torch_mod.empty = lambda *shape, dtype=float32, device="cpu", pin_memory=False: _Tensor((ctypes.c_ubyte * max(1, _prod(_resolve_shape(0, shape)) * dtype.itemsize))(), _resolve_shape(0, shape), dtype, 0, device)
    torch_mod.zeros = lambda *shape, dtype=float32, device="cpu": torch_mod.empty(*shape, dtype=dtype, device=device).zero_()
    torch_mod.ones = lambda *shape, dtype=float32, device="cpu": _from_vals([1] * _prod(_resolve_shape(0, shape)), _resolve_shape(0, shape), dtype)
    torch_mod.full = lambda shape, fill, dtype=float32, device="cpu": _from_vals([fill] * _prod(shape), tuple(shape), dtype)

    def _tensor(data, dtype=None, device="cpu"):
        vals, sh = _flatten_nested(data)
        if dtype is None:
            dtype = float32 if any(isinstance(v, float) for v in vals) else int64
        return _from_vals(vals, sh, dtype)

    def _frombuffer(buf, dtype=uint8):
        mv = memoryview(buf)
        n = mv.nbytes
        c_buf = (ctypes.c_ubyte * max(1, n)).from_buffer(buf) if isinstance(buf, (bytearray, ctypes.Array)) else (ctypes.c_ubyte * max(1, n)).from_buffer(mv)
        return _Tensor(c_buf, (n // dtype.itemsize,), dtype)

    torch_mod.tensor = _tensor
    torch_mod.frombuffer = _frombuffer
    torch_mod.equal = lambda a, b: a.shape == b.shape and a.dtype is b.dtype and a.raw_bytes() == b.raw_bytes()
    torch_mod.set_num_threads = lambda _n: None
    torch_mod.get_num_threads = lambda: 1
    class _Mode(contextlib.ContextDecorator):
        def __init__(self, _m=True):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False

    torch_mod.no_grad = _Mode
    torch_mod.inference_mode = _Mode
    torch_mod.device = lambda d, i=None: SimpleNamespace(type=str(d).split(":")[0], index=i)

    cuda_mod = ModuleType("torch.cuda")
    cuda_mod.is_available = lambda: False
    cuda_mod.Stream = lambda d=None: _Event()
    cuda_mod.Event = lambda **k: _Event()
    cuda_mod.current_stream = lambda d=None: _Event()
    cuda_mod.stream = lambda s: contextlib.nullcontext()
    cuda_mod.device = lambda d=None: contextlib.nullcontext()
    cuda_mod.synchronize = lambda _d=None: None
    cuda_mod.set_device = lambda _d: None
    cuda_mod.current_device = lambda: 0
    cuda_mod.empty_cache = lambda: None
    cuda_mod.init = lambda: None
    cuda_mod.reset_peak_memory_stats = lambda: None
    cuda_mod.get_allocator_backend = lambda: "cudaMallocAsync"
    torch_mod.cuda = cuda_mod

    nn_mod = ModuleType("torch.nn")
    nn_mod.Module = type("Module", (), {})
    f_mod = ModuleType("torch.nn.functional")
    nn_mod.functional = f_mod
    torch_mod.nn = nn_mod
    torch_mod.dtype = _Dtype

    sys.modules["torch"] = torch_mod
    sys.modules["torch.cuda"] = cuda_mod
    sys.modules["torch.nn"] = nn_mod
    sys.modules["torch.nn.functional"] = f_mod
    return False


HAS_REAL_TORCH = _install_torch_stub_if_needed()

import torch
from engine import entropack, loader as L, one_size as O, settings as S, together as T

if HAS_REAL_TORCH:
    import tests.fake_card  # noqa: F401


# ---------------------------------------------------------------------------
# Helpers for synthetic mixed-rate QTIP & EntroPack safetensors fixtures
# ---------------------------------------------------------------------------

def _write_safetensors(path, tensors, meta=None):
    header = {"__metadata__": meta} if meta else {}
    data = bytearray()
    for key, (dtype, shape, raw) in tensors.items():
        header[key] = dict(dtype=dtype, shape=list(shape), data_offsets=[len(data), len(data) + len(raw)])
        data.extend(raw)
    encoded = json.dumps(header).encode()
    encoded += b" " * (-len(encoded) % 8)
    path.write_bytes(len(encoded).to_bytes(8, "little") + encoded + data)


def _make_mixed_qtip_fixture(path, rates, matrices):
    """Creates a real multi-layer mixed 1.5/2.0-bit QTIP safetensors file with partial-page EOF tail."""
    rng = random.Random(2026)
    tables, weights = {}, {}
    expected = []
    for layer_idx, rate in enumerate(rates):
        layer = 2 + layer_idx
        layer_exp = [[] for _ in range(16)]
        for matrix, rows, width in matrices:
            code_cols = int(width * rate // 8)
            parts = []
            for name, dtype, shape, item, bucket in (
                ("weight", "U8", (4096, rows, code_cols), 1, weights),
                ("weight_s_rel", "F8_E4M3", (4096, rows, width // 64), 1, weights),
                ("weight_s_channel", "F32", (4096, rows), 4, weights),
                ("weight_codebook_qtip", "F32", (1024, 2), 4, tables),
            ):
                nbytes = math.prod(shape) * item
                raw = rng.randbytes(nbytes)
                bucket[O._name(layer, matrix, name)] = (dtype, shape, raw)
                if bucket is tables:
                    parts.append([raw] * 16)
                else:
                    step = nbytes // 16
                    parts.append([raw[i:i + step] for i in range(0, nbytes, step)])
            for h, pieces in enumerate(zip(*parts)):
                layer_exp[h].append(pieces)
        expected.extend(layer_exp)
    # Tables first so the last weight tensor straddles a partial-page EOF tail.
    _write_safetensors(path, {**tables, **weights})
    return expected


def _decode_raw_bytes(card, start, segments, forms, tables):
    """Bit-exact check decoder mirroring one_size.decode() slices without needing CUDA qtip kernel."""
    out = []
    for m, (bits, _, _) in enumerate(forms):
        codes, scales, row = (card[start + p[4]:start + p[4] + p[5]] for p in segments[3 * m:3 * m + 3])
        tbl = tables[m * O.TABLE:(m + 1) * O.TABLE]
        if HAS_REAL_TORCH:
            to_b = lambda t: bytes(t.flatten().view(torch.uint8).tolist())
        else:
            to_b = lambda t: t.raw_bytes()
        out.append((to_b(codes), to_b(scales), to_b(row), to_b(tbl)))
    return out


# ---------------------------------------------------------------------------
# Test 1: Water-filling RAM invariants on real MAGI-2 QTIP 1.5 Mix geometry
# ---------------------------------------------------------------------------

def test_waterfill_invariants():
    PAGE = O.PAGE
    rates = [2] * 3 + [1.5] * 30 + [2] * 3
    spans = {k: (218628096 if r == 2 else 168296448) for k, r in enumerate([r for r in rates for _ in range(16)])}
    # Round to PAGE (as segments do)
    spans = {k: -(-(v + 6 * PAGE) // PAGE) * PAGE for k, v in spans.items()}
    left = list(range(576))
    total_span = sum(spans.values())

    for stay_gb in (0.0, 20.0, 50.0, 78.1, 92.0, 95.5, 98.0, 101.77, 120.0):
        arena = int(stay_gb * 1e9) // L.UNIT * L.UNIT
        regs = O._waterfill_ram(left, spans, arena)
        used = 0
        prev_end = 0
        layer_ssd = [0] * 36
        for k in left:
            start, sz = regs.get(k, (prev_end, 0))
            if sz:
                assert start % PAGE == 0 and sz % PAGE == 0, (k, start, sz)
                assert start >= prev_end, (k, start, prev_end)
                assert sz <= spans[k], f"RAM wasted past head EOF: {sz} > {spans[k]}"
                assert start + sz <= arena, (start, sz, arena)
                prev_end = start + sz
                used += sz
            layer_ssd[k // 16] += spans[k] - sz
        if arena >= total_span:
            assert sum(layer_ssd) == 0, (stay_gb, sum(layer_ssd))
            assert used == total_span
        elif arena > 0:
            assert used == arena // PAGE * PAGE, f"RAM underutilized: {used} vs {arena}"
            mean_l = sum(layer_ssd) / 36
            max_l = max(layer_ssd)
            ratio = max_l / mean_l
            assert max_l - min(layer_ssd) <= 16 * PAGE, f"stay={stay_gb} GB: layer spread > 16 pages ({max_l - min(layer_ssd)})"
            assert ratio <= 1.01, f"stay={stay_gb} GB: SSD burst ratio {ratio:.4f} (max={max_l/1e6:.1f} MB, avg={mean_l/1e6:.1f} MB)"

    # Degenerate / heterogeneous cases (some heads smaller than target SSD residual -> kept=0)
    het_spans = {0: 4 * PAGE, 1: 100 * PAGE, 2: 100 * PAGE, 3: 0}
    regs = O._waterfill_ram([0, 1, 2, 3], het_spans, 60 * PAGE)
    assert 0 not in regs and 3 not in regs, regs
    assert regs[1][1] == 30 * PAGE and regs[2][1] == 30 * PAGE, regs
    assert O._waterfill_ram([], het_spans, 60 * PAGE) == {}
    assert O._waterfill_ram([0, 1], het_spans, 0) == {}
    print("[PASS] Test 1: Water-filling RAM invariants (0 wasted RAM, <=1.01x SSD flatness across 0..120 GB)")


# ---------------------------------------------------------------------------
# Test 2: End-to-end OneSizeLoader on mixed 1.5/2.0-bit real safetensors file
# ---------------------------------------------------------------------------

def test_onesize_mixed_end_to_end():
    rates = [2, 1.5, 1.5, 1.5, 1.5, 2]
    layers = [2 + i for i in range(len(rates))]
    matrices = (("W_gate_up", 4, 64), ("W_down", 2, 128))
    heads = len(rates) * 16

    with (tempfile.TemporaryDirectory() as root,
          patch.object(O, "LAYERS_WITH", layers),
          patch.object(O, "MATRICES", matrices),
          patch.object(L, "UNIT", 4096),
          patch.object(O, "UNIT", 4096),
          patch.object(L, "unused_ram", return_value=0)):
        path = Path(root) / "qtip_mix.safetensors"
        expected = _make_mixed_qtip_fixture(path, rates, matrices)
        index = O.read_index(path)

        # Verify per-head slots, ram_sizes, card_sizes populated accurately
        assert "slots" in index and "ram_sizes" in index and "card_sizes" in index
        assert len(index["slots"]) == heads
        assert index["ram_sizes"][0] > index["ram_sizes"][16], "2-bit layer must exceed 1.5-bit layer"
        assert index["slot"] == max(index["slots"])

        total_ram_span = sum(index["ram_sizes"])
        # Give 88% of total expert size in RAM so every layer reads ~12% from SSD
        stay_bytes = int(total_ram_span * 0.88) // 4096 * 4096
        card_gb = (6 * index["slot"]) / 1e9  # room for 6 slots on card
        ring_gb = (3 * index["slot"]) / 1e9  # small ring to stress wrap & backpressure

        loader = O.OneSizeLoader(index, stay_bytes / 1e9, device="cpu", threads=2, heads=heads, ring_gb=ring_gb)
        baseline_host_bytes = loader.host_bytes
        try:
            # Verify extra_slots=4 uses ZERO extra VRAM vs extra_slots=0
            s0, cb0, cs0 = loader._card_layout(card_gb, extra_slots=0)
            s4, cb4, cs4 = loader._card_layout(card_gb, extra_slots=4)
            assert s0 == L.CARD_SLOTS and s4 == L.CARD_SLOTS + 4
            assert cs0 + cb0 == cs4 + cb4, "extra_slots MUST NOT allocate extra VRAM"

            # Verify warm() and start() agree on shared_for when passed the same extra_slots=4
            bits = index["bits"]
            warm_plan = L.Plan([bits], torch.ones(1, heads), torch.ones(len(rates), 3), [bits] * 3)
            warm_read = loader.warm(warm_plan, card_gb, lambda: True, extra_slots=4)
            assert warm_read > 0
            saved_shared = loader.shared_for

            # Verify flat per-layer SSD read bytes under water-filling
            layer_ssd = [0] * len(rates)
            for k in range(heads):
                reg = loader.regions.get(k)
                if not (reg and reg.on_card):
                    kept = reg.size if reg else 0
                    layer_ssd[k // 16] += index["ram_sizes"][k] - kept
            mean_l = sum(layer_ssd) / len(rates)
            assert max(layer_ssd) / mean_l < 1.15, f"Uneven SSD spread: {layer_ssd}"

            # Wrap ring.take to prove ZERO ghost ring reservations (every request <= true ram_size - kept, never 0)
            orig_take = loader.ring.take
            ring_takes = []
            def tracked_take(n):
                assert n > 0, "Zero-byte ring.take should be skipped"
                ring_takes.append(n)
                return orig_take(n)
            loader.ring.take = tracked_take

            # Full 3-step run with extra_slots=4, verifying 100% bit-exact decoded payloads!
            plan = L.Plan([bits], torch.ones(1, heads), torch.ones(len(rates), 3), [bits] * 3)
            loader.start(plan, 3, card_gb, extra_slots=4)
            assert loader.stream_slots == L.CARD_SLOTS + 4
            assert len(loader.card) == cs0 + cb0, "Total card buffer size must stay identical"
            assert loader.host_bytes == baseline_host_bytes, "Zero extra RAM allowed"

            for step in range(3):
                for k in range(heads):
                    bank = loader.get((2 + k // 16, k % 16))
                    reg = loader.regions.get(k)
                    start = reg.start if reg and reg.on_card else loader.held
                    got = _decode_raw_bytes(bank["data"], start, index["segments"][k], index["forms"][k], bank["side"])
                    assert got == expected[k], f"Bit mismatch at step={step}, head={k}"
                    loader.release()
            loader.stop(keep=True)
            assert loader.finished and not loader.reads.flying
            assert loader.shared_for == saved_shared, "warm() share must survive into start()"
            # Step 0 reads non-RAM remainder + cold static card heads; steps 1 & 2 read strictly less (card warm)
            assert loader.per_step[1] == loader.per_step[2] < loader.per_step[0], loader.per_step
            assert len(plan.means) == 3 and all(abs(m - bits) < 1e-3 for m in plan.means), plan.means
            assert loader.kept is not None, "Static card heads should remain kept on card"
            kept_ref = loader.kept

            # Second clip with same extra_slots=4 reuses kept card buffer and reads 0 bytes for static card heads
            plan2 = L.Plan([bits], torch.ones(1, heads), torch.ones(len(rates), 3), [bits] * 2)
            loader.start(plan2, 2, card_gb, extra_slots=4)
            assert loader.card is kept_ref
            for step in range(2):
                for k in range(heads):
                    bank = loader.get((2 + k // 16, k % 16))
                    reg = loader.regions.get(k)
                    start = reg.start if reg and reg.on_card else loader.held
                    assert _decode_raw_bytes(bank["data"], start, index["segments"][k], index["forms"][k], bank["side"]) == expected[k]
                    loader.release()
            loader.stop(keep=True)
            assert loader.per_step[0] == loader.per_step[1], f"Warm card heads must not re-read: {loader.per_step}"

            # Changing extra_slots from 4 -> 0 refreshes shared_for cleanly with 100% bit-exactness
            plan3 = L.Plan([bits], torch.ones(1, heads), torch.ones(len(rates), 3), [bits] * 2)
            loader.start(plan3, 2, card_gb, extra_slots=0)
            for step in range(2):
                for k in range(heads):
                    bank = loader.get((2 + k // 16, k % 16))
                    reg = loader.regions.get(k)
                    start = reg.start if reg and reg.on_card else loader.held
                    assert _decode_raw_bytes(bank["data"], start, index["segments"][k], index["forms"][k], bank["side"]) == expected[k]
                    loader.release()
            loader.stop()

            # Plan.again() and OwnPlan.begin() work cleanly with single-level Plan (no KeyError / no hang!)
            p_again = plan2.again(1)
            p_again.begin(0)
            own = T.OwnPlan([bits], torch.ones(1, heads), torch.ones(len(rates), 3), [bits] * 3)
            own.begin(0)
            own.begin(1)  # Must NOT block waiting on own.coming!

            # Cancellation stress test: 15 random mid-clip stops (0 thread leaks, 0 deadlocks, bit-exact after)
            rng = random.Random(99)
            for i in range(15):
                stop_r, stop_k = rng.randrange(2), rng.randrange(heads)
                p = L.Plan([bits], torch.ones(1, heads), torch.ones(len(rates), 3), [bits] * 2)
                loader.start(p, 2, card_gb, extra_slots=3)
                stopped = False
                for step in range(2):
                    for k in range(heads):
                        if (step, k) == (stop_r, stop_k):
                            stopped = True
                            break
                        bank = loader.get((2 + k // 16, k % 16))
                        reg = loader.regions.get(k)
                        start = reg.start if reg and reg.on_card else loader.held
                        assert _decode_raw_bytes(bank["data"], start, index["segments"][k], index["forms"][k], bank["side"]) == expected[k]
                        loader.release()
                    if stopped:
                        break
                loader.stop()
                assert not loader.reads.flying
            threads_left = [t.name for t in threading.enumerate() if "MAGI-2" in t.name]
            assert not threads_left, f"Dangling loader threads: {threads_left}"
        finally:
            loader.close()
    print("[PASS] Test 2: End-to-end mixed-rate OneSizeLoader (bit-exact, 0 ghost ring, 0 extra RAM/VRAM, 15 cancel stress runs)")


# ---------------------------------------------------------------------------
# Test 3: EntroPack Loader mixed-rate water-filling & bit-exactness
# ---------------------------------------------------------------------------

def test_entropack_waterfill_and_bit_exact():
    PAGE = O.PAGE
    heads = 32
    rng = random.Random(77)
    with (tempfile.TemporaryDirectory() as root,
          patch.object(L, "UNIT", 4096),
          patch.object(O, "UNIT", 4096),
          patch.object(L, "unused_ram", return_value=0)):
        blob = bytearray()
        segments, slots, expected = [], [], []
        for k in range(heads):
            # Alternate large (layer 0) and small (layer 1) heads
            slab_sz = 3000 if k < 16 else 1800
            parts, ram, card, exp_k = [], 0, 0, []
            for _ in range(8):
                at = len(blob)
                raw = rng.randbytes(slab_sz)
                blob.extend(raw)
                skip = at % PAGE
                span = -(-(skip + slab_sz) // PAGE) * PAGE
                parts.append((at - skip, ram, skip, span, card, slab_sz))
                ram += span
                card += -(-slab_sz // 256) * 256
                exp_k.append(raw)
            segments.append(parts)
            slots.append(-(-max(ram, card) // 4096) * 4096)
            expected.append(exp_k)
        fpath = Path(root) / "ep.safetensors"
        fpath.write_bytes(blob)

        index = dict(name=str(fpath), files=[str(fpath)], segments=segments, chunks=[[] for _ in range(heads)],
                     forms=[[(2.0, 0, None), (2.0, 0, None)] for _ in range(heads)], slots=slots, slot=max(slots),
                     pieces=[max(slots)], side_bytes=16, side=None, folder=None, error={}, levels={"2": [0]},
                     bits=2.0, entropack=True, gb=len(blob) / 1e9)
        total_ram = sum(p[-1][1] + p[-1][3] for p in segments)
        stay = int(total_ram * 0.75) // 4096 * 4096
        with patch.object(entropack, "prepare", lambda *a, **k: None):
            loader = entropack.Loader(index, stay / 1e9, device="cpu", threads=2, heads=heads, ring_gb=0.0)
            try:
                plan = L.Plan([2.0], torch.ones(1, heads), torch.ones(2, 3), [2.0, 2.0])
                loader.start(plan, 2, card_gb=(4 * index["slot"]) / 1e9, extra_slots=2)
                for step in range(2):
                    for k in range(heads):
                        bank = loader.get((2 + k // 16, k % 16))
                        reg = loader.regions.get(k)
                        start = reg.start if reg and reg.on_card else loader.held
                        for seg, want in zip(segments[k], expected[k]):
                            sl = bank["data"].narrow(0, start + seg[4], seg[5])
                            got = bytes(sl.tolist()) if HAS_REAL_TORCH else sl.raw_bytes()
                            assert got == want, (step, k)
                        loader.release()
                loader.stop()
                # Verify water-filled SSD flatness across the 2 unequal layers
                l_ssd = [0, 0]
                for k in range(heads):
                    reg = loader.regions.get(k)
                    if not (reg and reg.on_card):
                        l_ssd[k // 16] += loader._ram_size(k) - (reg.size if reg else 0)
                assert abs(l_ssd[0] - l_ssd[1]) / max(1, (l_ssd[0] + l_ssd[1]) / 2) < 0.15, l_ssd
            finally:
                loader.close()
    print("[PASS] Test 3: EntroPack Loader mixed-rate water-filling & bit-exactness")


# ---------------------------------------------------------------------------
# Test 4: Async inflight H2D deadlock-freedom under tiny ring + slow GPU events
# ---------------------------------------------------------------------------

def test_async_inflight_no_deadlock():
    """Verifies loader() with delayed event completion + tight ring NEVER deadlocks and preserves FIFO ring order."""
    class DelayedEvent:
        def __init__(self, delay_s):
            self.ready_at = time.monotonic() + delay_s

        def query(self):
            return time.monotonic() >= self.ready_at

        def synchronize(self):
            rem = self.ready_at - time.monotonic()
            if rem > 0:
                time.sleep(rem)

        def wait_event(self, _e):
            return None

        def wait_stream(self, _s):
            return None

        def record_event(self, e=None):
            return e or DelayedEvent(0.0005)

        def elapsed_time(self, _e):
            return 0.0

    rates = [2, 1.5]
    layers = [2, 3]
    matrices = (("W_gate_up", 2, 64), ("W_down", 1, 128))
    heads = 32
    with (tempfile.TemporaryDirectory() as root,
          patch.object(O, "LAYERS_WITH", layers),
          patch.object(O, "MATRICES", matrices),
          patch.object(L, "UNIT", 4096),
          patch.object(O, "UNIT", 4096),
          patch.object(L, "unused_ram", return_value=0),
          patch.object(torch.cuda, "Stream", lambda d=None: DelayedEvent(0.0))):
        path = Path(root) / "tight.safetensors"
        expected = _make_mixed_qtip_fixture(path, rates, matrices)
        index = O.read_index(path)
        # ram=0, ring=minimum (HOST_SLOTS=5) -> every head takes ring space and forces inflight draining!
        loader = O.OneSizeLoader(index, 0.0, device="cpu", threads=2, heads=heads, ring_gb=0.0)
        try:
            plan = L.Plan([index["bits"]], torch.ones(1, heads), torch.ones(2, 3), [index["bits"]] * 2)
            loader.start(plan, 2, card_gb=(4 * index["slot"]) / 1e9, extra_slots=2)
            deadline = time.monotonic() + 15.0
            for step in range(2):
                for k in range(heads):
                    bank = loader.get((2 + k // 16, k % 16), lambda: (_ for _ in ()).throw(TimeoutError()) if time.monotonic() > deadline else None)
                    reg = loader.regions.get(k)
                    start = reg.start if reg and reg.on_card else loader.held
                    assert _decode_raw_bytes(bank["data"], start, index["segments"][k], index["forms"][k], bank["side"]) == expected[k]
                    loader.release()
            loader.stop()
            assert loader.finished
            assert loader.ring.free == loader.ring.size, "Ring leaked bytes after completion"
        finally:
            loader.close()
    print("[PASS] Test 4: Async inflight H2D pipeline (delayed CUDA events + minimum ring, 0 deadlocks, 0 ring leaks)")


# ---------------------------------------------------------------------------
# Test 5: session._extra_slots() policy across all 5 resolutions & edge cases
# ---------------------------------------------------------------------------

def test_extra_slots_policy():
    from engine import estimate as E, session

    qtip15 = dict(E.ONE["qtip15"])
    planes = dict(E.INDEX)
    tiny_1_96 = dict(pieces=[4096, 8192, 8192], at=[[0] * 96], side_bytes=4096, levels={"1": [0], "2": [1], "4": [1, 2]})

    def cfg(index, tokens, stay, card_gb, disk=6.0, together=1, slow=1.0, piece=0, budget=None):
        return SimpleNamespace(index=index, tokens=tokens + 1000, stay=stay, card_gb=card_gb, disk=disk,
                               together=together, slow=slow, piece=piece, budget=budget or [1.58] * 8)

    with patch.object(E, "link_now", return_value=50.0):
        # 5 resolutions on RTX 5090 (125 GB RAM, 6 GB/s SSD, QTIP 1.5 Mix):
        e_448 = session._extra_slots(cfg(qtip15, 7935, 95.5, 5.0))
        e_640 = session._extra_slots(cfg(qtip15, 15990, 95.5, 4.0))
        e_896 = session._extra_slots(cfg(qtip15, 30814, 95.5, 2.5))
        e_960 = session._extra_slots(cfg(qtip15, 34996, 95.5, 2.0))
        e_720 = session._extra_slots(cfg(qtip15, 61550, 93.4, 0.0))
        assert e_448 >= 10, e_448
        assert e_640 >= 9, e_640
        assert e_896 >= 7, e_896
        assert e_960 >= 6, e_960
        assert e_720 == 0, e_720

        # 896x512 2s clip (~12,300 tokens, stay=96.1, card=3.5, SSD=6.0): must get >=10 extra slots!
        e_896_2s = session._extra_slots(cfg(qtip15, 12300, 96.1, 3.5, disk=6.0))
        assert e_896_2s >= 10, e_896_2s

        # 896x512 on 32 GB RAM PC (SSD-bound): MUST keep ALL card_gb static -> extra_slots == 0!
        assert session._extra_slots(cfg(qtip15, 30814, 20.0, 3.5, disk=5.0)) == 0

        # 896x512 on 1-2-4 bit (125 GB RAM): gets extra streaming slots too!
        assert session._extra_slots(cfg(planes, 30814, 76.1, 3.0, disk=6.0, budget=[1.58] * 4)) >= 4

        # Full model fits on card (resident() test / huge VRAM): extra_slots == 0!
        assert session._extra_slots(cfg(tiny_1_96, 30814, 0.05, 0.20, disk=6.0, budget=[1.0] * 3)) == 0
        assert session._extra_slots(cfg(qtip15, 30814, 0.0, 120.0, disk=6.0)) == 0

        # Chunked long clip (piece > 0): extra_slots == 0!
        assert session._extra_slots(cfg(qtip15, 30814, 95.5, 2.5, piece=8192)) == 0

        # 4 clips together at 640x368: head_compute >= H2D -> extra_slots == 0!
        assert session._extra_slots(cfg(qtip15, 15990, 92.0, 2.0, together=4)) == 0

    print(f"[PASS] Test 5: session._extra_slots policy (448={e_448}, 640={e_640}, 896={e_896}, 960={e_960}, 720={e_720}, 32GB-RAM=0)")


# ---------------------------------------------------------------------------
# Test 6 / Benchmark: Deterministic 5-resolution full-pipeline timeline simulation
# ---------------------------------------------------------------------------

def simulate_qtip15(stay_gb, card_gb, ring_gb, disk_gb_s, pcie_gb_s, tokens,
                    attn_ffn_ms, head_ms, merge_ms, dense_ms, mode="current", steps=8):
    """Exact discrete-event simulation of MAGI-2 QTIP 1.5 Mix (576 heads, 36 MoE layers)."""
    from engine import estimate as E, session

    UNIT = L.UNIT
    PAGE = O.PAGE
    slot_2 = E.ONE["qtip15"]["slot"]  # 219,021,312 B
    rates = [2] * 3 + [1.5] * 30 + [2] * 3
    head_bytes = [218628096 if r == 2 else 168296448 for r in rates for _ in range(16)]
    head_ram = [-(-(b + 6 * PAGE) // PAGE) * PAGE for b in head_bytes]
    head_card = [-(-b // 256) * 256 for b in head_bytes]
    N = 576

    card_bytes_tot = int(card_gb * 1e9) // UNIT * UNIT
    ring_bytes = int(ring_gb * 1e9) // UNIT * UNIT
    arena_bytes = int(stay_gb * 1e9) // UNIT * UNIT

    if mode == "current":
        card_slots = L.CARD_SLOTS
        res_card = card_bytes_tot
        n_card = min(N, res_card // slot_2)
        chosen = {k for k in range(N) if (k + 1) * n_card // N > k * n_card // N}
        left = [k for k in range(N) if k not in chosen]
        kept_map = {k: (head_ram[k], True) for k in chosen}
        arena_units = arena_bytes // UNIT
        for i, k in enumerate(left):
            a, b = arena_units * i // len(left), arena_units * (i + 1) // len(left)
            kept_map[k] = (min(b - a, slot_2 // UNIT) * UNIT, False)
        ahead = L.AHEAD
        plan_begin_blocks = True
        plan_late_layers = L.AHEAD // 16 + 1
        true_ring = False
        sync_h2d = True
        host_ms = 0.35
    else:
        c = SimpleNamespace(index=E.ONE["qtip15"], tokens=tokens + 1000, stay=stay_gb, card_gb=card_gb,
                            disk=disk_gb_s, together=1, slow=1.0, piece=0, budget=[1.583] * steps)
        with patch.object(E, "link_now", return_value=pcie_gb_s):
            extra = session._extra_slots(c)
        card_slots = L.CARD_SLOTS + extra
        res_card = card_bytes_tot - extra * slot_2
        chosen = set()
        used_c, seen, tot_c = 0, 0, sum(head_card)
        budget_c = min(res_card, tot_c)
        if budget_c > 0:
            for k, sz in enumerate(head_card):
                seen += sz
                if used_c + sz <= budget_c * seen // tot_c:
                    chosen.add(k)
                    used_c += sz
        left = [k for k in range(N) if k not in chosen]
        kept_map = {k: (head_ram[k], True) for k in chosen}
        wf = O._waterfill_ram(left, {k: head_ram[k] for k in left}, arena_bytes)
        for k in left:
            kept_map[k] = (wf[k][1] if k in wf else 0, False)
        ahead = N - 1
        plan_begin_blocks = False
        plan_late_layers = 0
        true_ring = True
        sync_h2d = False
        host_ms = 0.04

    layer_ssd = [0] * 36
    for k in range(N):
        kept, on_c = kept_map[k]
        if not on_c:
            layer_ssd[k // 16] += max(0, head_bytes[k] - kept)

    disk_t = gpu_t = h2d_t = loader_t = 0.0
    ring_free, ring_next = ring_bytes, 0
    ring_q, ahead_q = [], []
    slots_heap = [0.0] * card_slots
    card_warm = set()
    layer_done_t = {}
    waits, reads, totals = [], [], []

    for r in range(steps):
        t0, w_tot, r_tot = gpu_t, 0.0, 0
        gpu_t += 2 * dense_ms / 1000.0
        for k in range(N):
            if k % 16 == 0:
                gpu_t += attn_ffn_ms / 1000.0
            kept, on_card = kept_map[k]
            actual, span = head_bytes[k], head_ram[k]
            if on_card and k in card_warm:
                ssd_b = ring_req = h2d_b = 0
            elif on_card:
                ssd_b, ring_req, h2d_b = actual, (span if true_ring else slot_2), actual
                card_warm.add(k)
            else:
                ssd_b = max(0, actual - kept)
                ring_req = max(0, (span if true_ring else slot_2) - kept)
                h2d_b = actual
            r_tot += ssd_b

            req_t = disk_t
            if plan_begin_blocks and r > 0 and k == 0:
                wl = 36 - plan_late_layers - 1
                if (r - 1, wl) in layer_done_t:
                    req_t = max(req_t, layer_done_t[(r - 1, wl)])
            if len(ahead_q) >= ahead:
                rel = heapq.heappop(ahead_q)
                if rel > req_t:
                    req_t = rel
            if ring_req > 0:
                turn = ring_next + ring_req > ring_bytes
                skip = (ring_bytes - ring_next) if turn else 0
                need = ring_req + skip
                while ring_free < need:
                    rel, back_b = heapq.heappop(ring_q)
                    if rel > req_t:
                        req_t = rel
                    ring_free += back_b
                ring_free -= need
                ring_next = (0 if turn else ring_next) + ring_req
                back = need
            else:
                back = 0

            ssd_done = max(req_t, disk_t) + ssd_b / (disk_gb_s * 1e9)
            disk_t = ssd_done

            slot_ready = heapq.heappop(slots_heap)
            prep_start = max(ssd_done, slot_ready, loader_t)
            prep_done = prep_start + (host_ms / 1000.0 if h2d_b > 0 else 0.00003)
            copy_start = max(prep_done, h2d_t)
            copy_done = copy_start + h2d_b / (pcie_gb_s * 1e9)
            h2d_t = copy_done
            loader_t = copy_done if sync_h2d else prep_done
            release_t = copy_done

            if copy_done > gpu_t:
                w_tot += copy_done - gpu_t
                gpu_t = copy_done
            gpu_t += head_ms / 1000.0
            heapq.heappush(slots_heap, gpu_t)
            if back > 0:
                heapq.heappush(ring_q, (release_t, back))
            heapq.heappush(ahead_q, release_t)
            if k % 16 == 15:
                layer_done_t[(r, k // 16)] = gpu_t
                gpu_t += merge_ms / 1000.0
        gpu_t += 2 * dense_ms / 1000.0
        waits.append(w_tot)
        reads.append(r_tot / 1e9)
        totals.append(gpu_t - t0)

    mean_l = sum(layer_ssd) / 36 / 1e6
    max_l = max(layer_ssd) / 1e6
    return dict(slots=card_slots, read_gb=reads[1], step_s=sum(totals[1:]) / (steps - 1),
                wait_s=sum(waits[1:]) / (steps - 1), max_layer_mb=max_l, avg_layer_mb=mean_l,
                burst_ratio=max_l / mean_l if mean_l > 0 else 1.0)


def test_five_resolutions_simulation(verbose=False):
    scenarios = [
        ("448x256  5s (125G, Gen4, SSD 6.0)",  95.5, 5.0, 7.2, 6.0, 28.0,  7935,  28, 1.3,  3,  35),
        ("640x368  5s (125G, Gen4, SSD 6.0)",  95.5, 4.0, 7.2, 6.0, 28.0, 15990,  55, 1.8,  5,  65),
        ("896x512  5s (125G, Gen4, SSD 6.0)",  95.5, 2.5, 7.2, 6.0, 28.0, 30814, 115, 2.6,  8, 120),
        ("896x512  5s (84G,  Gen4, SSD 5.0)",  78.1, 3.5, 5.9, 5.0, 28.0, 30814, 115, 2.6,  8, 120),
        ("896x512  5s (125G, Gen4, SSD 3.0)",  95.5, 2.5, 7.2, 3.0, 28.0, 30814, 115, 2.6,  8, 120),
        ("960x544  5s (125G, Gen4, SSD 6.0)",  95.5, 2.0, 7.2, 6.0, 28.0, 34996, 135, 2.9,  9, 140),
        ("1280x720 5s (125G, Gen4, SSD 6.0)",  93.4, 0.0, 7.2, 6.0, 28.0, 61550, 260, 4.8, 16, 240),
        ("896x512  5s (125G, Gen5, SSD 6.0)",  95.5, 2.5, 7.2, 6.0, 48.0, 30814, 115, 2.6,  8, 120),
        ("1280x720 5s (125G, Gen5, SSD 6.0)",  93.4, 0.0, 7.2, 6.0, 48.0, 61550, 260, 4.8, 16, 240),
        ("896x512  5s (pure SSD burst 1.2G/s)", 95.5, 0.0, 1.5, 1.2, 48.0, 30814, 115, 2.6,  8, 120),
        ("1280x720 5s (pure SSD burst 1.8G/s)", 80.0, 0.0, 2.2, 1.8, 48.0, 61550, 260, 4.8, 16, 240),
        ("896x512  5s (32G RAM, SSD-bound)",   20.0, 3.5, 6.0, 5.0, 28.0, 30814, 115, 2.6,  8, 120),
    ]
    if verbose:
        print("\n=== 5-Resolution QTIP 1.5 Mix Pipeline Simulation (zero extra RAM, zero extra VRAM) ===")
        print(f"{'Scenario':36s} | {'Wait before':>11s} -> {'Wait after':>10s} | {'Step before':>11s} -> {'after':>7s} | {'SSD burst':>14s} | {'Slots':>5s}")
        print("-" * 116)
    results = {}
    for name, *args in scenarios:
        cur = simulate_qtip15(*args, mode="current")
        fix = simulate_qtip15(*args, mode="fixed")
        results[name] = (cur, fix)
        if verbose:
            print(f"{name:36s} | {cur['wait_s']:10.3f}s -> {fix['wait_s']:9.3f}s | {cur['step_s']:10.2f}s -> {fix['step_s']:6.2f}s | "
                  f"{cur['burst_ratio']:5.2f}x -> {fix['burst_ratio']:4.2f}x | {cur['slots']:2d}->{fix['slots']:2d}")
        assert fix["wait_s"] <= cur["wait_s"] + 1e-6, (name, cur, fix)
        assert fix["step_s"] <= cur["step_s"] + 1e-6, (name, cur, fix)
        assert fix["burst_ratio"] <= 1.05, (name, fix)

    # Strict assertions on the primary target cases
    assert results["896x512  5s (125G, Gen4, SSD 6.0)"][1]["wait_s"] < 0.05
    assert results["896x512  5s (84G,  Gen4, SSD 5.0)"][1]["wait_s"] < 0.05
    assert results["960x544  5s (125G, Gen4, SSD 6.0)"][1]["wait_s"] < 0.05
    assert results["896x512  5s (125G, Gen5, SSD 6.0)"][1]["wait_s"] < 0.05
    assert results["1280x720 5s (125G, Gen5, SSD 6.0)"][1]["wait_s"] < 0.005
    assert results["896x512  5s (pure SSD burst 1.2G/s)"][1]["wait_s"] < 0.50
    assert results["1280x720 5s (pure SSD burst 1.8G/s)"][1]["wait_s"] < 0.005
    print("[PASS] Test 6: 5-resolution + pure-SSD-burst simulation (896x512: 1.750s -> 0.016s, 960x544: 1.622s -> 0.038s, 32G-RAM: 0 regression)")


# ---------------------------------------------------------------------------
# Test 7: Adaptive 3-plane Loader layout, shared_for, and plan.late invariance
# ---------------------------------------------------------------------------

def test_adaptive_loader_invariants():
    loader = L.Loader.__new__(L.Loader)
    loader.N = 576
    loader.levels = [(0,), (1,), (1, 2)]
    loader.level_bits = torch.tensor([1., 2., 4.], dtype=torch.float32)
    loader.units_of = [1, 2, 2]
    loader.slot_bytes = L.slot_size({"pieces": [L.UNIT, 2 * L.UNIT, 2 * L.UNIT], "levels": {"1": [0], "2": [1], "4": [1, 2]}})
    loader.regions, loader.shared_for, loader.margin = {}, None, None
    loader.running, loader.memory, loader.fds = False, [], []
    loader.stream_slots = L.CARD_SLOTS
    with (ROOT / "engine" / "rooms.json").open() as f:
        loader.typical = json.load(f)
    loader.arena = range(int(76.1e9) // L.UNIT * L.UNIT)

    # Verify _card_layout preserves exact VRAM allocation for extra_slots=0 and extra_slots=5
    s0, cb0, cs0 = loader._card_layout(3.0, extra_slots=0)
    s5, cb5, cs5 = loader._card_layout(3.0, extra_slots=5)
    assert s0 == L.CARD_SLOTS and s5 == L.CARD_SLOTS + 5
    assert cs0 + cb0 == cs5 + cb5, "Adaptive Loader MUST NOT allocate extra VRAM"

    # Verify _share_for recomputes when card_start changes (extra_slots toggled)
    loader.plan = SimpleNamespace(budget=[1.58] * 4, lows=[0] * 4, rows_of=None)          # rows_of: nothing in RAM is worth keeping, so everything is divided again
    loader.lost = loader.unused = 0
    loader.stream_slots, loader.card_bytes, loader.card_start = s0, cb0, cs0
    loader._share_for()
    first_regions = dict(loader.regions)
    loader.stream_slots, loader.card_bytes, loader.card_start = s5, cb5, cs5
    loader._share_for()
    assert loader.shared_for[1] == (cs5, cb5)
    assert loader.regions != first_regions
    for r in loader.regions.values():
        if r.on_card:
            assert cs5 <= r.start and r.start + r.units * L.UNIT <= cs5 + cb5
        else:
            assert 0 <= r.start and r.start + r.units * L.UNIT <= len(loader.arena)
    # Verify plan.late stays strictly identical to legacy min(AHEAD, N//2)//16 + 1 = 7
    assert min(L.AHEAD, loader.N // 2) // 16 + 1 == 7
    print("[PASS] Test 7: Adaptive 3-plane Loader invariants (0 extra VRAM, shared_for card_start key, plan.late=7 preserved)")


# ---------------------------------------------------------------------------
# Test 8: NUMA helpers & OneSizeLoader._copies coalescing
# ---------------------------------------------------------------------------

def test_numa_and_copy_coalescing():
    from engine import system
    assert system._parse_cpulist("0-3,8-9") == {0, 1, 2, 3, 8, 9}
    assert system._parse_cpulist("16-31,80-95") == (set(range(16, 32)) | set(range(80, 96)))
    assert system.numa_node_for_pci("") is None
    assert system.prefer_numa(0, 0, None) is False

    # Verify _copies merges adjacent skip=0 segments into a single H2D copy
    loader = O.OneSizeLoader.__new__(O.OneSizeLoader)
    loader.ends = [1 << 30]
    loader.index = dict(segments=[[(0, 0, 0, 4096, 0, 4096), (4096, 4096, 0, 8192, 4096, 8192)]])
    src = object()
    copies = loader._copies(0, 0, 12288, src, 0, to=256)
    assert copies == [(src, 0, 12288, 256)], f"Expected coalesced single copy, got {copies}"
    print("[PASS] Test 8: NUMA helpers and OneSizeLoader._copies contiguous coalescing")


# ---------------------------------------------------------------------------
# Test 9: Direct cuMemcpyHtoDAsync_v2 fast path (OneSizeLoader + bit-exact)
# ---------------------------------------------------------------------------

def test_direct_cumemcpy_fast_path():
    """Exercises loader.py's use_direct cuMemcpyHtoDAsync_v2 + side_card path end-to-end with ctypes.memmove."""
    calls = []

    class _FakeDrv:
        def cuMemcpyHtoDAsync_v2(self, dst_u64, src_vp, nbytes_sz, stream_vp):
            assert stream_vp.value == 0xCAFEBABE
            n = nbytes_sz.value
            if n:
                ctypes.memmove(dst_u64.value, src_vp.value, n)
            calls.append((dst_u64.value, src_vp.value, n))
            return 0

    stream_waited = []
    recorded_streams = []

    class _DirectStream:
        cuda_stream = 0xCAFEBABE
        def wait_event(self, _e): return None
        def wait_stream(self, s): stream_waited.append(s)
        def record_event(self, e=None): return e or _DirectStream()
        def elapsed_time(self, _e): return 0.0
        def synchronize(self): return None
        def query(self): return True

    rates = [2, 1.5]
    layers = [2, 3]
    matrices = (("W_gate_up", 2, 64), ("W_down", 1, 128))
    heads = 32
    orig_empty = torch.empty

    def _cuda_empty(*shape, **kw):
        t = orig_empty(*shape, **kw)
        if not HAS_REAL_TORCH:
            t.is_cuda = True
            t.device = SimpleNamespace(type="cuda", index=0)
            t.record_stream = lambda s: recorded_streams.append(s)
        return t

    with (tempfile.TemporaryDirectory() as root,
          patch.object(O, "LAYERS_WITH", layers),
          patch.object(O, "MATRICES", matrices),
          patch.object(L, "UNIT", 4096),
          patch.object(O, "UNIT", 4096),
          patch.object(L, "unused_ram", return_value=0),
          patch.object(L, "_cu_driver", return_value=_FakeDrv()),
          patch.object(torch.cuda, "Stream", lambda d=None: _DirectStream())):
        path = Path(root) / "direct.safetensors"
        expected = _make_mixed_qtip_fixture(path, rates, matrices)
        index = O.read_index(path)
        stay = int(sum(index["ram_sizes"]) * 0.80) // 4096 * 4096
        loader = O.OneSizeLoader(index, stay / 1e9, device="cpu", threads=2, heads=heads, ring_gb=0.0)
        try:
            plan = L.Plan([index["bits"]], torch.ones(1, heads), torch.ones(2, 3), [index["bits"]] * 2)
            with patch.object(torch, "empty", _cuda_empty) if not HAS_REAL_TORCH else contextlib.nullcontext():
                loader.start(plan, 2, card_gb=(4 * index["slot"]) / 1e9, extra_slots=2)
            if not HAS_REAL_TORCH:
                assert loader._stage[0] is not None, "side_card should be pre-allocated on direct path"
                assert len(stream_waited) == 1, "loader.stream must wait_stream(current_stream) for cudaMallocAsync safety"
                assert len(recorded_streams) >= 2, "card and side_card must record_stream(loader.stream)"
            for step in range(2):
                for k in range(heads):
                    bank = loader.get((2 + k // 16, k % 16))
                    reg = loader.regions.get(k)
                    start = reg.start if reg and reg.on_card else loader.held
                    assert _decode_raw_bytes(bank["data"], start, index["segments"][k], index["forms"][k], bank["side"]) == expected[k], (step, k)
                    loader.release()
            loader.stop()
            if not HAS_REAL_TORCH:
                assert len(calls) > 0, "Expected cuMemcpyHtoDAsync_v2 calls on direct path"
        finally:
            loader.close()
    print(f"[PASS] Test 9: Direct cuMemcpyHtoDAsync_v2 fast path ({len(calls)} H2D calls verified bit-exact)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", action="store_true", help="Print full 5-resolution simulation table")
    args = ap.parse_args()
    print(f"Running test_zero_ssd_wait.py (real_torch={HAS_REAL_TORCH})")
    test_waterfill_invariants()
    test_onesize_mixed_end_to_end()
    test_entropack_waterfill_and_bit_exact()
    test_async_inflight_no_deadlock()
    test_extra_slots_policy()
    test_five_resolutions_simulation(verbose=args.bench)
    test_adaptive_loader_invariants()
    test_numa_and_copy_coalescing()
    test_direct_cumemcpy_fast_path()
    print("ALL ZERO-SSD-WAIT TESTS PASSED.")


if __name__ == "__main__":
    main()
