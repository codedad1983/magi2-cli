"""CPU & GPU verification and benchmark suite for engine.entropack_decode and experts.decode_entropack.

CPU tests run anywhere (no GPU, no cubin, no fixtures needed):
    python tests/test_entropack_decode.py

GPU tests auto-run on CUDA machines when engine/entropack*.cubin is built, or with flags:
    python tests/test_entropack_decode.py --fixtures /path/to/fixtures
    python tests/test_entropack_decode.py --fixtures /path/to/fixtures --bench-overlap
    python tests/test_entropack_decode.py --shard1 ... --shard2 ... --shard3 ... --shard4 ...
"""
from __future__ import annotations

import argparse
import ast
import ctypes
import json
import math
from pathlib import Path
import struct
import sys
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine import entropack_decode as epd
from engine import experts


# ---------------------------------------------------------------------------
# Synthetic header / slab builders (pure CPU)
# ---------------------------------------------------------------------------

def _aligned16(n: int) -> int:
    return (n + 15) & ~15


def _pack_header(meta: dict) -> bytes:
    raw = json.dumps(meta, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _make_lattice_meta(
    rows: int,
    cols: int,
    *,
    num_tiles: int = 128,
    payload_words: int = 65536,
    freq_len: int = 512,
    dtype: str = "bfloat16",
    extra_header: dict | None = None,
) -> dict:
    hdr = {"compress_method": "lattice_rans"}
    if extra_header:
        hdr.update(extra_header)
    return {
        "compress_method": "lattice_rans",
        "dtype": dtype,
        "shape": [rows, cols],
        "buffer_names": ["payload", "offsets", "states", "stream_meta", "freq_tables", "scales", "layout"],
        "buffer_dtypes": ["uint16", "uint32", "uint32", "int32", "uint16", "float32", "int64"],
        "buffer_shapes": [
            [payload_words],
            [num_tiles + 1],
            [num_tiles, 32],
            [17, 4],
            [freq_len],
            [rows],
            [3],
        ],
        "header": hdr,
    }


def _make_raw_slab(tensor: torch.Tensor) -> bytes:
    t = tensor.detach().cpu().contiguous()
    dtype_name = str(t.dtype).removeprefix("torch.")
    meta = {
        "compress_method": "raw",
        "dtype": dtype_name,
        "shape": list(t.shape),
        "buffer_names": ["data"],
        "buffer_dtypes": [dtype_name],
        "buffer_shapes": [list(t.shape)],
        "header": {"compress_method": "raw"},
    }
    head = _pack_header(meta)
    start = _aligned16(len(head))
    data_bytes = ctypes.string_at(t.data_ptr(), t.numel() * t.element_size())
    total = _aligned16(start + len(data_bytes))
    buf = bytearray(total)
    buf[: len(head)] = head
    buf[start : start + len(data_bytes)] = data_bytes
    return bytes(buf)


def _assert_raises(exc_type, substr: str, fn) -> None:
    try:
        fn()
    except exc_type as exc:
        if substr:
            assert substr.lower() in str(exc).lower(), f"Expected {substr!r} in {exc!r}"
        return
    raise AssertionError(f"Expected {exc_type.__name__}({substr!r}), but call succeeded")


# ---------------------------------------------------------------------------
# 1. CPU Unit Tests (run locally right now)
# ---------------------------------------------------------------------------

def test_read_lattice_rans_basic() -> None:
    for rows, cols, num_tiles, words, freq_len in (
        (64 * 4096, 512, 9216, 12_345_678, 412),
        (64 * 512, 2048, 4608, 6_111_223, 389),
        (6144, 6144, 2592, 4_000_001, 2048),
        (6144, 6144, 2592, 4_000_001, 2600),
        (6144, 6144, 2592, 4_000_001, 3072),
        (1024, 512, 36, 98765, 3073),
    ):
        meta = _make_lattice_meta(rows, cols, num_tiles=num_tiles, payload_words=words, freq_len=freq_len)
        header = _pack_header(meta)
        what = epd.read(header)

        assert what.compress_method == "lattice_rans"
        assert what.dtype == torch.bfloat16
        assert what.shape == (rows, cols)
        assert what.rows == rows and what.cols == cols
        assert what.padded_cols == ((cols + 7) & ~7)
        assert what.vecs_per_row == what.padded_cols // 8
        assert what.num_vectors == rows * what.vecs_per_row
        assert what.num_tiles == num_tiles
        assert what.freq_len == freq_len
        assert what.prob_bits is None and what.table_size is None
        assert what.tile_elements is None and what.tile_vectors is None

        # Verify exact 16-byte-aligned offset math
        cursor = _aligned16(len(header))
        assert what.header_bytes == cursor
        expected_sizes = [
            ("payload", words * 2),
            ("offsets", (num_tiles + 1) * 4),
            ("states", num_tiles * 32 * 4),
            ("stream_meta", 17 * 4 * 4),
            ("freq_tables", freq_len * 2),
            ("scales", rows * 4),
            ("layout", 3 * 8),
        ]
        for name, size in expected_sizes:
            start, got_size = what.offsets[name]
            assert start == cursor and (start % 16) == 0
            assert got_size == size
            cursor = _aligned16(cursor + size)
        assert what.total_bytes == cursor and (what.total_bytes % 16) == 0

        # Shared memory & scratch sizing (kShlutMaxFreqLen = 3072 -> MAX_SHLUT_SHARED = 47,104 B)
        if freq_len <= 3072:
            assert what.shared_bytes == 17 * 2048 + freq_len * 4
            assert what.shared_bytes <= epd.MAX_SHLUT_SHARED == 47_104 < 49_152
        else:
            assert what.shared_bytes == 0
        assert what.scratch_bytes == epd.SCRATCH_BYTES
        assert epd.scratch_bytes(what) == epd.SCRATCH_BYTES

        # Dict-style access compatibility
        assert what["shape"] == (rows, cols)
        assert what["dtype"] == torch.bfloat16
        assert what["compress_method"] == "lattice_rans"
        assert what["num_tiles"] == num_tiles
        assert what["total_bytes"] == cursor
        assert what["buffer_names"] == meta["buffer_names"]
        assert what.get("nonexistent", "fallback") == "fallback"
        assert "shape" in what and "offsets" in what and "buffer_shapes" in what
        assert "shape" in set(what.keys()) and len(what) == len(list(what.keys()))

    # Also accepts bytearray, memoryview, and CPU uint8 tensor
    hdr = _pack_header(_make_lattice_meta(16, 64, num_tiles=2, payload_words=100, freq_len=64))
    w_bytes = epd.read(hdr)
    assert epd.read(bytearray(hdr)) == w_bytes
    assert epd.read(memoryview(hdr)) == w_bytes
    assert epd.read(torch.tensor(list(hdr), dtype=torch.uint8)) == w_bytes


def test_read_unpadded_cols() -> None:
    for cols, expected_padded in ((1, 8), (7, 8), (8, 8), (9, 16), (13, 16), (513, 520)):
        meta = _make_lattice_meta(32, cols, num_tiles=4, payload_words=512, freq_len=128)
        what = epd.read(_pack_header(meta))
        assert what.cols == cols
        assert what.padded_cols == expected_padded
        assert what.vecs_per_row == expected_padded // 8
        assert what.num_vectors == 32 * (expected_padded // 8)


def test_scratch_layout_and_optional_header_hints() -> None:
    # Verify exact 21b shared scratch ABI byte offsets
    assert epd.SHLUT_MAX_FREQ_LEN == 3072
    assert epd.MAX_SHLUT_SHARED == 47_104
    assert epd.PLAN_OFFSET == 0 and epd.PLAN_BYTES == 64
    assert epd.SHLUT_SYM_OFFSET == 64 and epd.SHLUT_SYM_BYTES == 34_816
    assert epd.SHLUT_FB_OFFSET == 34_880 and epd.SHLUT_FB_BYTES == 12_288
    assert epd.WIDE_LUT_OFFSET == 47_168 and epd.WIDE_LUT_BYTES == 4_456_448
    assert epd.ERROR_OFFSET == 4_503_616
    assert epd.BATCH_SLOTS == 8
    assert epd.BATCH_SCRATCH_OFFSET == 4_503_680
    assert epd.BATCH_SLOT_BYTES == 47_232
    assert epd.BATCH_SCRATCH_BYTES == 377_856
    assert epd.SMALL_SCRATCH_BYTES == 47_232
    assert epd.SCRATCH_BYTES == 4_881_536
    assert epd.scratch_bytes() == 4_881_536

    # shlut8-eligible up to freq_len == 3072 with explicit max_alpha <= 255
    w_small = epd.read(_pack_header(_make_lattice_meta(
        64, 512, num_tiles=3, payload_words=500, freq_len=3072,
        extra_header={"prob_bits": 11, "max_alpha": 255, "tile_elements": 16384},
    )))
    assert w_small.prob_bits == 11 and w_small.table_size == 2048
    assert w_small.tile_elements == 16384 and w_small.tile_vectors == max(32, 16384 // 9)
    assert w_small.shared_bytes == 47_104
    assert w_small.scratch_bytes == epd.SMALL_SCRATCH_BYTES == 47_232
    assert epd.scratch_bytes(w_small) == 47_232

    # shlut8-eligible via freq_len <= 255 (guarantees max_alpha <= 255)
    w_tiny = epd.read(_pack_header(_make_lattice_meta(
        64, 512, num_tiles=3, payload_words=500, freq_len=200,
        extra_header={"prob_bits": 10},
    )))
    assert w_tiny.table_size == 1024
    assert w_tiny.shared_bytes == 17 * 1024 + 200 * 4
    assert w_tiny.scratch_bytes == epd.SMALL_SCRATCH_BYTES

    # max_alpha > 255 -> needs wide_lut
    w_wide_alpha = epd.read(_pack_header(_make_lattice_meta(
        64, 512, num_tiles=3, payload_words=500, freq_len=1500,
        extra_header={"prob_bits": 11, "max_alpha": 256},
    )))
    assert w_wide_alpha.scratch_bytes == epd.SCRATCH_BYTES

    # prob_bits == 12 -> wide_lut, shared == 0
    w_pb12 = epd.read(_pack_header(_make_lattice_meta(
        64, 512, num_tiles=3, payload_words=500, freq_len=500,
        extra_header={"prob_bits": 12, "max_alpha": 100},
    )))
    assert w_pb12.table_size == 4096
    assert w_pb12.shared_bytes == 0
    assert w_pb12.scratch_bytes == epd.SCRATCH_BYTES

    # freq_len > 3072 -> wide_lut, shared == 0
    w_fl = epd.read(_pack_header(_make_lattice_meta(
        64, 512, num_tiles=3, payload_words=500, freq_len=3073,
        extra_header={"prob_bits": 11, "max_alpha": 100},
    )))
    assert w_fl.shared_bytes == 0
    assert w_fl.scratch_bytes == epd.SCRATCH_BYTES


def test_auto_int8_stage_resolution() -> None:
    # 64 experts gate slab = 134,217,728 elements
    elems = 64 * 4096 * 512
    # 1.7 bpp -> payload ~ 13.5M uint16 words (~27 MB)
    w_17 = epd.read(_pack_header(_make_lattice_meta(64 * 4096, 512, num_tiles=4608, payload_words=13_500_000, freq_len=400)))
    # 3.4 bpp -> payload ~ 27.5M uint16 words (~55 MB)
    w_34 = epd.read(_pack_header(_make_lattice_meta(64 * 4096, 512, num_tiles=9216, payload_words=27_500_000, freq_len=700)))
    # 4.4 bpp -> still <= 4.5 bpp
    w_44 = epd.read(_pack_header(_make_lattice_meta(64 * 4096, 512, num_tiles=9216, payload_words=int(elems * 4.3 / 16), freq_len=900)))
    # 5.5 bpp -> > 4.5 bpp, must fall back to BF16 stage
    w_55 = epd.read(_pack_header(_make_lattice_meta(64 * 4096, 512, num_tiles=9216, payload_words=int(elems * 5.5 / 16), freq_len=1500)))

    assert epd._resolve_int8_stage("auto", (w_17, w_34, w_44)) is True
    assert epd._resolve_int8_stage("auto", (w_17, w_55)) is False
    assert epd._resolve_int8_stage(True, (w_55,)) is True
    assert epd._resolve_int8_stage(False, (w_17,)) is False
    _assert_raises(ValueError, "use_int8_stage", lambda: epd._resolve_int8_stage("invalid", (w_17,)))


def test_read_and_decode_raw_cpu() -> None:
    gen = torch.Generator().manual_seed(42)
    src = torch.randn((37, 53), generator=gen).bfloat16()
    raw_bytes = _make_raw_slab(src)
    what = epd.read(raw_bytes)
    assert what.compress_method == "raw"
    assert what.shape == (37, 53)
    assert what.dtype == torch.bfloat16
    assert what.scratch_bytes == 0
    assert epd.scratch_bytes(what) == 0
    assert what.shared_bytes == 0
    assert what.total_bytes == len(raw_bytes)

    slab = torch.tensor(list(raw_bytes), dtype=torch.uint8)
    got = epd.decode(slab, what)
    assert torch.equal(got, src)
    assert got.data_ptr() != slab.data_ptr() + what.offsets["data"][0]

    # Pre-allocated out tensor
    dst = torch.empty_like(src)
    ret = epd.decode(slab, what, out=dst)
    assert ret is dst and torch.equal(dst, src)

    # INT8 tuple out on raw slab
    out_i8 = torch.empty((37, 53), dtype=torch.int8)
    out_s = torch.empty(37, dtype=torch.float32)
    ret_i8 = epd.decode(slab, what, out=(out_i8, out_s))
    assert ret_i8 == (out_i8, out_s)
    rel_err = (out_i8.float() * out_s[:, None] - src.float()).norm() / src.float().norm()
    assert rel_err < 0.02

    # Unaligned slice fallback
    padded = torch.zeros(len(raw_bytes) + 3, dtype=torch.uint8)
    padded[3 : 3 + len(raw_bytes)] = slab
    assert torch.equal(epd.decode(padded[3:], what), src)

    # decompress() shim on CPU raw slab
    assert torch.equal(epd.decompress(slab), src)


def test_read_error_cases() -> None:
    # Truncated length prefix (< 8 bytes)
    _assert_raises(ValueError, "Need 8 bytes", lambda: epd.read(b""))
    _assert_raises(ValueError, "Need 8 bytes", lambda: epd.read(b"\x01\x02\x03"))

    # Truncated JSON payload
    hdr = _pack_header(_make_lattice_meta(16, 64))
    (declared_len,) = struct.unpack_from("<Q", hdr, 0)
    _assert_raises(ValueError, f"Need {8 + declared_len} bytes", lambda: epd.read(hdr[: 8 + declared_len - 1]))

    # Invalid length (0 or huge)
    _assert_raises(ValueError, "Invalid EntroPack header length", lambda: epd.read(struct.pack("<Q", 0)))
    _assert_raises(ValueError, "Invalid EntroPack header length", lambda: epd.read(struct.pack("<Q", 1 << 40)))

    # Bad JSON / UTF-8 / non-object
    bad_json = b"{not valid json"
    _assert_raises(ValueError, "Invalid EntroPack header JSON", lambda: epd.read(struct.pack("<Q", len(bad_json)) + bad_json))
    arr_json = b"[1,2,3]"
    _assert_raises(ValueError, "JSON object", lambda: epd.read(struct.pack("<Q", len(arr_json)) + arr_json))

    # Missing required fields
    base = _make_lattice_meta(16, 64)
    for field in ("compress_method", "dtype", "shape", "buffer_names", "buffer_dtypes", "buffer_shapes", "header"):
        bad = dict(base)
        del bad[field]
        _assert_raises(ValueError, "missing fields", lambda b=bad: epd.read(_pack_header(b)))

    # Duplicate buffer names
    dup = dict(base)
    dup["buffer_names"] = ["payload", "payload", "states", "stream_meta", "freq_tables", "scales", "layout"]
    _assert_raises(ValueError, "repeats buffer names", lambda: epd.read(_pack_header(dup)))

    # Unsupported method
    bad_method = dict(base, compress_method="tile_ans", header={"compress_method": "tile_ans"})
    _assert_raises(ValueError, "Unsupported EntroPack compress_method", lambda: epd.read(_pack_header(bad_method)))

    # Mismatched header compress_method
    bad_mismatch = dict(base, header={"compress_method": "raw"})
    _assert_raises(ValueError, "mismatch", lambda: epd.read(_pack_header(bad_mismatch)))

    # Wrong buffer shape / dtype
    bad_states = _make_lattice_meta(16, 64, num_tiles=4)
    bad_states["buffer_shapes"][2] = [3, 32]
    _assert_raises(ValueError, "states must be", lambda: epd.read(_pack_header(bad_states)))

    bad_meta_shape = _make_lattice_meta(16, 64, num_tiles=4)
    bad_meta_shape["buffer_shapes"][3] = [16, 4]
    _assert_raises(ValueError, "stream_meta must be", lambda: epd.read(_pack_header(bad_meta_shape)))

    bad_dtype = _make_lattice_meta(16, 64)
    bad_dtype["buffer_dtypes"][0] = "int32"
    _assert_raises(ValueError, "buffer 'payload'", lambda: epd.read(_pack_header(bad_dtype)))

    bad_type_name = _make_lattice_meta(16, 64, dtype="not_a_dtype")
    _assert_raises(ValueError, "Unsupported EntroPack torch dtype", lambda: epd.read(_pack_header(bad_type_name)))


def test_static_zero_sync_and_no_forbidden_imports() -> None:
    src = (ROOT / "engine" / "entropack_decode.py").read_text(encoding="utf-8")
    tree = ast.parse(src)

    # 1. Zero cupy or entropack imports anywhere in the module
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                assert top not in ("cupy", "entropack"), f"Forbidden import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            assert mod not in ("cupy", "entropack"), f"Forbidden from-import: {node.module}"

    # 2. Zero sync calls inside hot-path functions
    forbidden_attrs = {"item", "cpu", "tolist", "synchronize", "numpy"}
    hot_funcs = {
        "decode",
        "pack_experts_h256",
        "decode_experts",
        "_launch",
        "_launch_build_lut_batch",
        "_launch_decode_int8_batch",
        "_launch_decode_pack_fused",
        "_launch_pack_boundary",
        "_fused_shared_bytes",
        "_slab_supports_fused",
        "_get_scratch",
        "_resolve_scratch",
        "_marshal_arg",
        "_resolve_int8_stage",
        "_has_batch_vram",
    }
    by_name = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    for fn_name in hot_funcs:
        fn_node = by_name[fn_name]
        for node in ast.walk(fn_node):
            if isinstance(node, ast.Attribute) and node.attr in forbidden_attrs:
                raise AssertionError(f"Forbidden sync/CPU attribute .{node.attr} found inside {fn_name}()")


def test_arg_marshaling_grid_and_experts_wrapper() -> None:
    t = torch.zeros(16, dtype=torch.uint8)
    m_ptr = epd._marshal_arg(t)
    assert isinstance(m_ptr, ctypes.c_void_p) and m_ptr.value == t.data_ptr()

    m_none = epd._marshal_arg(None)
    assert isinstance(m_none, ctypes.c_void_p) and m_none.value is None

    big = (1 << 35) + 7
    m_i64 = epd._marshal_arg(ctypes.c_int64(big))
    assert isinstance(m_i64, ctypes.c_int64) and ctypes.sizeof(m_i64) == 8 and m_i64.value == big

    m_i32 = epd._marshal_arg(123)
    assert isinstance(m_i32, ctypes.c_int) and ctypes.sizeof(m_i32) == 4 and m_i32.value == 123

    m_f32 = epd._marshal_arg(0.5)
    assert isinstance(m_f32, ctypes.c_float) and ctypes.sizeof(m_f32) == 4 and m_f32.value == 0.5

    m_cf32 = epd._marshal_arg(ctypes.c_float(0.25))
    assert isinstance(m_cf32, ctypes.c_float) and ctypes.sizeof(m_cf32) == 4 and m_cf32.value == 0.25

    # Verify 1D / 2D / 3D grid normalization
    assert epd._normalize_grid(8) == (8, 1, 1)
    assert epd._normalize_grid((1152, 4)) == (1152, 4, 1)
    assert epd._normalize_grid((16, 4, 2)) == (16, 4, 2)
    _assert_raises(ValueError, "1..3 dims", lambda: epd._normalize_grid(()))
    _assert_raises(ValueError, "1..3 dims", lambda: epd._normalize_grid((1, 2, 3, 4)))

    # Verify experts.decode_entropack defaults to use_int8_stage="auto" and forwards cleanly
    sentinel = [torch.empty(0)] * 4
    with patch.object(epd, "decode_experts", return_value=sentinel) as mock_de:
        got = experts.decode_entropack("g", "d", "gw", "dw")
        assert got is sentinel
        mock_de.assert_called_once_with("g", "d", "gw", "dw", use_int8_stage="auto", scratch=None)
    with patch.object(epd, "decode_experts", return_value=sentinel) as mock_de:
        got = experts.decode_entropack("g", "d", "gw", "dw", use_int8_stage=False, scratch="s")
        assert got is sentinel
        mock_de.assert_called_once_with("g", "d", "gw", "dw", use_int8_stage=False, scratch="s")


def test_batched_kernel_abi_mock() -> None:
    """Verify exact argument counts, types, null slots, and 2D grids for 21b batched kernels on CPU."""
    calls: list[tuple] = []

    def fake_mod(name, grid, threads, smem, *args):
        calls.append((name, grid, threads, smem, args))

    w_g0 = epd.read(_pack_header(_make_lattice_meta(64 * 4096, 512, num_tiles=4600, payload_words=100, freq_len=410)))
    w_g1 = epd.read(_pack_header(_make_lattice_meta(64 * 4096, 512, num_tiles=4610, payload_words=120, freq_len=420)))
    w_d = [
        epd.read(_pack_header(_make_lattice_meta(64 * 512, 2048, num_tiles=2300 + i * 7, payload_words=80, freq_len=350 + i)))
        for i in range(4)
    ]
    # Allocate tiny dummy slabs large enough for header + offsets (use small synthetic metas for actual buffers)
    tiny_whats = [
        epd.read(_pack_header(_make_lattice_meta(16, 512, num_tiles=10 + i, payload_words=32, freq_len=100 + i)))
        for i in range(8)
    ]
    tiny_slabs = tuple(torch.zeros(w.total_bytes, dtype=torch.uint8) for w in tiny_whats)
    scratch = torch.zeros(epd.SCRATCH_BYTES, dtype=torch.uint8)
    batch_buf = scratch.narrow(0, epd.BATCH_SCRATCH_OFFSET, epd.BATCH_SCRATCH_BYTES)
    err = scratch.narrow(0, epd.ERROR_OFFSET, 4).view(torch.int32)
    out_i8 = torch.zeros(4 * 16 * 512, dtype=torch.int8)

    # 1. ep_build_lut_batch with all 8 slabs
    epd._launch_build_lut_batch(fake_mod, tiny_slabs, tuple(tiny_whats), batch_buf, err)
    name, grid, threads, smem, args = calls.pop()
    assert name == "ep_build_lut_batch" and grid == 8 and threads == 544 and smem == 0
    assert len(args) == 35
    for k in range(8):
        lk, mk, fk, flk = args[4 * k : 4 * k + 4]
        assert lk.data_ptr() == tiny_slabs[k].data_ptr() + tiny_whats[k].offsets["layout"][0]
        assert mk.data_ptr() == tiny_slabs[k].data_ptr() + tiny_whats[k].offsets["stream_meta"][0]
        assert fk.data_ptr() == tiny_slabs[k].data_ptr() + tiny_whats[k].offsets["freq_tables"][0]
        assert flk == 100 + k
    assert args[32].data_ptr() == scratch.data_ptr() + epd.BATCH_SCRATCH_OFFSET
    assert args[33] == 8 and args[34].data_ptr() == scratch.data_ptr() + epd.ERROR_OFFSET

    # 2. ep_build_lut_batch with partial batch (3 slabs -> slots 3..7 must be None/0)
    epd._launch_build_lut_batch(fake_mod, tiny_slabs[:3], tuple(tiny_whats[:3]), batch_buf, err)
    name, grid, threads, smem, args = calls.pop()
    assert name == "ep_build_lut_batch" and grid == 3 and len(args) == 35
    for k in range(3, 8):
        assert args[4 * k : 4 * k + 4] == (None, None, None, 0)

    # 3. ep_decode_int8_batch with 2 slabs (gate batch)
    epd._launch_decode_int8_batch(fake_mod, tiny_slabs[0:2], tuple(tiny_whats[0:2]), batch_buf, 0, out_i8, err)
    name, grid, threads, smem, args = calls.pop()
    assert name == "ep_decode_int8_batch"
    assert grid == (epd._cdiv(11, 8), 2) and threads == 256 and smem == epd.MAX_SHLUT_SHARED == 47_104
    assert len(args) == 28
    assert args[4] == 10 and args[9] == 11
    assert args[10:15] == (None, None, None, None, 0)
    assert args[15:20] == (None, None, None, None, 0)
    assert args[20].data_ptr() == batch_buf.data_ptr()
    assert args[21] == 0 and args[22].data_ptr() == out_i8.data_ptr()
    assert args[23] == 512 and args[24] == 512
    assert isinstance(args[25], ctypes.c_int64) and args[25].value == tiny_whats[0].num_vectors
    assert args[26] == 2 and args[27].data_ptr() == err.data_ptr()

    # 4. ep_decode_int8_batch with 4 slabs (down batch)
    epd._launch_decode_int8_batch(fake_mod, tiny_slabs[4:8], tuple(tiny_whats[4:8]), batch_buf, 4, out_i8, err)
    name, grid, threads, smem, args = calls.pop()
    assert name == "ep_decode_int8_batch"
    assert grid == (epd._cdiv(17, 8), 4) and threads == 256 and smem == 47_104
    assert len(args) == 28 and args[21] == 4 and args[26] == 4
    assert [args[5 * k + 4] for k in range(4)] == [14, 15, 16, 17]
    assert not calls

    # Ensure realistic 64E gate/down shapes validate cleanly
    assert w_g0.num_tiles == 4600 and w_g1.num_tiles == 4610 and max(w.num_tiles for w in w_d) == 2321


def test_fused_kernel_abi_and_boundary_math_cpu() -> None:
    """Verify 21c fused kernel ABIs, tile-boundary partition exactness, and int16 H256 parity on CPU."""
    calls: list[tuple] = []

    def fake_mod(name, grid, threads, smem, *args):
        calls.append((name, grid, threads, smem, args))

    # 1. Mock ABI check for ep_decode_pack_{gate,down}_fused (34 args) and ep_pack_boundary_{gate,down} (18 args)
    g_whats = tuple(
        epd.read(_pack_header(_make_lattice_meta(4096, 512, num_tiles=70 + i, payload_words=64, freq_len=150 + i)))
        for i in range(4)
    )
    d_whats = tuple(
        epd.read(_pack_header(_make_lattice_meta(512, 2048, num_tiles=35 + i, payload_words=64, freq_len=180 + i)))
        for i in range(4)
    )
    g_slabs = tuple(torch.zeros(w.total_bytes, dtype=torch.uint8) for w in g_whats)
    d_slabs = tuple(torch.zeros(w.total_bytes, dtype=torch.uint8) for w in d_whats)
    scratch = torch.zeros(epd.SCRATCH_BYTES, dtype=torch.uint8)
    batch_buf = scratch.narrow(0, epd.BATCH_SCRATCH_OFFSET, epd.BATCH_SCRATCH_BYTES)
    err = scratch.narrow(0, epd.ERROR_OFFSET, 4).view(torch.int32)
    g_bank = torch.zeros((4, 4096, 512), dtype=torch.int8)
    g_scales = torch.zeros((4, 4096), dtype=torch.float32)
    d_bank = torch.zeros((4, 512, 2048), dtype=torch.int8)
    d_scales = torch.zeros((4, 512), dtype=torch.float32)
    b_buf = torch.zeros(4 * 72 * 2048, dtype=torch.int8)

    epd._launch_decode_pack_fused(fake_mod, False, g_slabs, g_whats, batch_buf, 0, g_bank, g_scales, b_buf, 72, 1, 0, err)
    name, grid, threads, smem, args = calls.pop()
    assert name == "ep_decode_pack_gate_fused" and grid == (epd._cdiv(73, 8), 4) and threads == 256
    assert smem == epd._aligned(17 * 2048 + 153 * 4) + 8 * 1024 <= epd.MAX_FUSED_GATE_SHARED
    assert len(args) == 34 and args[25] == 0 and args[29] == 72 and args[30] == 1 and args[32] == 4

    epd._launch_pack_boundary(fake_mod, False, b_buf, 72, g_slabs, g_whats, batch_buf, 0, g_bank, g_scales, 1, 0, err)
    name, grid, threads, smem, args = calls.pop()
    assert name == "ep_pack_boundary_gate" and grid == (epd._cdiv(72, 8), 4) and threads == 256 and smem == 0
    assert len(args) == 18 and args[1] == 72 and args[11] == 0 and args[14] == 1 and args[16] == 4

    epd._launch_decode_pack_fused(fake_mod, True, d_slabs[:2], d_whats[:2], batch_buf, 4, d_bank, d_scales, b_buf, 37, 1, 0, err)
    name, grid, threads, smem, args = calls.pop()
    assert name == "ep_decode_pack_down_fused" and grid == (epd._cdiv(36, 8), 2) and threads == 256
    assert smem == epd._aligned(17 * 2048 + 181 * 4) + 8 * 4096 <= epd.MAX_FUSED_DOWN_SHARED
    assert len(args) == 34 and args[12:18] == (None, None, None, None, None, 0) and args[25] == 4 and args[32] == 2

    epd._launch_pack_boundary(fake_mod, True, b_buf, 37, d_slabs[:2], d_whats[:2], batch_buf, 4, d_bank, d_scales, 1, 0, err)
    name, grid, threads, smem, args = calls.pop()
    assert name == "ep_pack_boundary_down" and grid == (epd._cdiv(35, 8), 2) and threads == 256 and smem == 0
    assert len(args) == 18 and args[6:10] == (None, 0, None, 0) and args[11] == 4 and args[16] == 2
    assert not calls

    # Verify _slab_supports_fused rejects tiny tiles where tile_vectors < vecs_per_row
    w_tiny_tile = epd.read(_pack_header(_make_lattice_meta(512, 2048, num_tiles=2000, payload_words=64, freq_len=150)))
    assert not epd._slab_supports_fused(w_tiny_tile)
    w_real_gate = epd.read(_pack_header(_make_lattice_meta(64 * 4096, 512, num_tiles=4610, payload_words=64, freq_len=400)))
    w_real_down = epd.read(_pack_header(_make_lattice_meta(64 * 512, 2048, num_tiles=2305, payload_words=64, freq_len=400)))
    assert epd._slab_supports_fused(w_real_gate) and epd._slab_supports_fused(w_real_down)

    # 2. Exact tile-boundary coverage simulation matching ep_decode_step_fused + ep_pack_boundary_body
    for rows, vpr, tile_vectors in (
        (64 * 4096, 64, 3640),   # real 64E gate_up
        (64 * 512, 256, 3640),   # real 64E down
        (512, 64, 3640),         # single/few tiles, short tail
        (17, 256, 3640),         # short final tile with tile_count < vpr (17*256=4352 -> tail=712, or 15*256=3840 -> tail=200 < 256)
        (15, 256, 3640),         # final tile_count = 200 < 256
        (32, 64, 256),           # exact row-aligned tile_vectors
        (30, 64, 1001),          # prime tile_vectors
        (10, 64, 640),           # num_tiles == 1
    ):
        vpr_shift = 6 if vpr == 64 else 8
        num_vectors = rows * vpr
        num_tiles = epd._cdiv(num_vectors, tile_vectors)
        interior_count = [0] * rows
        b_row_vecs: dict[int, int] = {}

        for tile in range(num_tiles):
            tile_begin = tile * tile_vectors
            tile_end = min(num_vectors, tile_begin + tile_vectors)
            tile_count = tile_end - tile_begin
            first_full = (tile_begin + vpr - 1) >> vpr_shift
            last_full_excl = tile_end >> vpr_shift

            # Walk backward steps identically to ep_decode_pack_tile
            rem = tile_count & 31
            out_off = tile_count - rem
            steps = []
            if rem != 0:
                steps.append((tile_begin + out_off, rem, False))
            while out_off > 0:
                out_off -= 32
                steps.append((tile_begin + out_off, 32, True))

            active_row_vecs: dict[int, int] = {}
            for vec0, step_len, full_warp in steps:
                vec_last = vec0 + step_len - 1
                row_lo = vec0 >> vpr_shift
                row_hi = vec_last >> vpr_shift
                assert row_hi - row_lo <= 1

                # Phase A: row_hi
                hi_vecs = [vec0 + ln for ln in range(step_len) if ((vec0 + ln) >> vpr_shift) == row_hi]
                if row_hi >= last_full_excl:
                    for v in hi_vecs:
                        b_row_vecs[tile] = b_row_vecs.get(tile, 0) + 1
                elif row_hi < first_full:
                    for v in hi_vecs:
                        b_row_vecs[tile - 1] = b_row_vecs.get(tile - 1, 0) + 1
                else:
                    active_row_vecs[row_hi] = active_row_vecs.get(row_hi, 0) + len(hi_vecs)
                    if full_warp and (row_hi << vpr_shift) >= vec0:
                        assert active_row_vecs.pop(row_hi) == vpr
                        interior_count[row_hi] += 1
                    else:
                        assert not ((row_hi << vpr_shift) >= vec0), "Remainder step unexpectedly completed full row"

                # Phase B: row_lo
                if row_lo != row_hi:
                    lo_vecs = [vec0 + ln for ln in range(step_len) if ((vec0 + ln) >> vpr_shift) == row_lo]
                    if row_lo < first_full:
                        for v in lo_vecs:
                            b_row_vecs[tile - 1] = b_row_vecs.get(tile - 1, 0) + 1
                    else:
                        active_row_vecs[row_lo] = active_row_vecs.get(row_lo, 0) + len(lo_vecs)

            assert not active_row_vecs, f"Unflushed interior rows left in tile {tile}: {active_row_vecs}"

        # Boundary pack pass
        for b in range(num_tiles - 1):
            cut = (b + 1) * tile_vectors
            if (cut & (vpr - 1)) == 0:
                assert b not in b_row_vecs
                continue
            assert b_row_vecs.pop(b) == vpr
            r = cut >> vpr_shift
            interior_count[r] += 1
        assert not b_row_vecs
        assert all(c == 1 for c in interior_count), f"Coverage failure for {(rows, vpr, tile_vectors)}"

    # 3. Exact lossless int16 H256 parity vs float32 H256 on [-127, 127] + worst-case adversarial +/-127
    h4 = torch.full((4, 4), 1, dtype=torch.int32) - 2 * torch.eye(4, dtype=torch.int32).flip(1)
    h16 = torch.kron(h4, h4)
    h256_i = torch.kron(h16, h16)
    gen = torch.Generator().manual_seed(123)
    x_rand = torch.randint(-127, 128, (64, 256), generator=gen, dtype=torch.int32)
    # Row 0 maximizes |h256 @ x| = 127 * 256 = 32,512 < 32,767
    x_rand[0] = h256_i[0] * 127
    x_rand[1] = -h256_i[0] * 127
    y_i32 = x_rand @ h256_i
    assert int(y_i32.abs().max().item()) == 127 * 256 == 32_512 < 32_767
    y_i16 = y_i32.to(torch.int16).to(torch.float32)
    y_f32 = x_rand.to(torch.float32) @ h256_i.to(torch.float32)
    assert torch.equal(y_i16, y_f32), "int16 H256 did not match float32 H256 bit-for-bit!"


# ---------------------------------------------------------------------------
# 2. GPU Verification Suite (runs on CUDA GPUs with prebuilt cubin)
# ---------------------------------------------------------------------------

def _cubin_available() -> bool:
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability()
    from engine.cu import file_for
    name = "entropack.cubin" if major >= 10 else file_for("entropack.sm86.cubin")
    return (ROOT / "engine" / name).is_file()


def _h256_matrix(device: torch.device) -> torch.Tensor:
    h = 0.5 - torch.eye(4, dtype=torch.float32, device=device).flip(1)
    h = torch.kron(h, h)
    return torch.kron(h, h)


def _rotate_h256(x: torch.Tensor) -> torch.Tensor:
    return (x.reshape(-1, 256).float() @ _h256_matrix(x.device)).view(x.shape)


def _reference_swiglu_experts(
    x: torch.Tensor,
    w_gate_up: torch.Tensor,
    w_down: torch.Tensor,
    tokens: torch.Tensor,
    weights: torch.Tensor,
    counts: torch.Tensor,
) -> torch.Tensor:
    """Unrotated pure-PyTorch reference for experts.apply."""
    T = x.shape[0]
    acc = torch.zeros((T, 512), dtype=torch.float32, device=x.device)
    xf = x.float()
    pos = 0
    for e, c in enumerate(counts.tolist()):
        if c == 0:
            continue
        tok_e = tokens[pos : pos + c].long()
        w_e = weights[pos : pos + c].float()
        pos += c
        g, u = (xf[tok_e] @ w_gate_up[e].float().T).chunk(2, dim=1)
        g = g.clamp(max=7.0)
        u = u.clamp(-7.0, 7.0)
        h = g * torch.sigmoid(1.702 * g) * (u + 1.0)
        out_e = h @ w_down[e].float().T
        acc.index_add_(0, tok_e, out_e * w_e[:, None])
    return acc


def _pick_expert_slabs(fixtures_dir: str, *, prefer_17b: bool = False):
    """Locate 64-expert gate/up and down slabs from fixtures_dir, returning (g_slabs, d_slabs, g_whats, d_whats, names)."""
    fdir = Path(fixtures_dir)
    bins = sorted(fdir.glob("*.bin")) if fdir.is_dir() else []
    gates, downs = [], []
    for p in bins:
        raw = p.read_bytes()
        w = epd.read(raw)
        bpp = (w.total_bytes * 8.0) / (w.rows * w.cols)
        if w.shape == (64 * 4096, 512) and w.compress_method == "lattice_rans":
            gates.append((p.name, bpp, raw, w))
        elif w.shape == (64 * 512, 2048) and w.compress_method == "lattice_rans":
            downs.append((p.name, bpp, raw, w))
    if not gates or not downs:
        return None
    if prefer_17b:
        gates.sort(key=lambda x: (0 if ("1.7" in x[0] or "1p7" in x[0] or "1_7" in x[0]) else 1, x[1], x[0]))
        downs.sort(key=lambda x: (0 if ("1.7" in x[0] or "1p7" in x[0] or "1_7" in x[0]) else 1, x[1], x[0]))
    dev = torch.device("cuda")
    g_pick = [gates[i % len(gates)] for i in range(4)]
    d_pick = [downs[i % len(downs)] for i in range(4)]
    g_slabs = tuple(torch.frombuffer(bytearray(x[2]), dtype=torch.uint8).to(dev) for x in g_pick)
    d_slabs = tuple(torch.frombuffer(bytearray(x[2]), dtype=torch.uint8).to(dev) for x in d_pick)
    g_whats = tuple(x[3] for x in g_pick)
    d_whats = tuple(x[3] for x in d_pick)
    return g_slabs, d_slabs, g_whats, d_whats, ([x[0] for x in g_pick], [x[0] for x in d_pick])


def _legacy_decode_experts(
    gate_slabs,
    down_slabs,
    gate_whats,
    down_whats,
    *,
    int8_stage: bool,
) -> list[torch.Tensor]:
    """Milestone 1 reference single-slab decode using legacy ep_h256_pack_experts."""
    dev = gate_slabs[0].device
    mod = epd._module(dev)
    scratch = epd._get_scratch(dev, epd.SCRATCH_BYTES)
    gate_bank = torch.empty((256, 4096, 512), dtype=torch.int8, device=dev)
    gate_scales = torch.empty((256, 4096), dtype=torch.float32, device=dev)
    down_bank = torch.empty((256, 512, 2048), dtype=torch.int8, device=dev)
    down_scales = torch.empty((256, 512), dtype=torch.float32, device=dev)

    if int8_stage:
        stage_i8 = torch.empty(64 * 4096 * 512, dtype=torch.int8, device=dev)
        stage_s = torch.empty(64 * 4096, dtype=torch.float32, device=dev)
    else:
        stage_bf = torch.empty(64 * 4096 * 512, dtype=torch.bfloat16, device=dev)

    for down_flag, slabs, whats, bank, scales in (
        (0, gate_slabs, gate_whats, gate_bank, gate_scales),
        (1, down_slabs, down_whats, down_bank, down_scales),
    ):
        for j, (slab, what) in enumerate(zip(slabs, whats)):
            n_elems = what.rows * what.cols
            if int8_stage:
                buf_i8 = stage_i8.narrow(0, 0, n_elems).view(what.rows, what.cols)
                buf_s = stage_s.narrow(0, 0, what.rows)
                epd.decode(slab, what, (buf_i8, buf_s), scratch=scratch)
                epd._launch(
                    mod, "ep_h256_pack_experts", 64 * (1 if down_flag else 8), 256, 0,
                    buf_i8, buf_s, 0, bank, scales, 64, down_flag, j * 64,
                )
            else:
                buf_bf = stage_bf.narrow(0, 0, n_elems).view(what.rows, what.cols)
                epd.decode(slab, what, buf_bf, scratch=scratch)
                epd._launch(
                    mod, "ep_h256_pack_experts", 64 * (1 if down_flag else 8), 256, 0,
                    buf_bf, None, 1, bank, scales, 64, down_flag, j * 64,
                )
    return [gate_bank, gate_scales, down_bank, down_scales]


def test_gpu_h256_pack_and_experts_apply() -> None:
    if not _cubin_available():
        print("[SKIP] test_gpu_h256_pack_and_experts_apply (no CUDA or entropack cubin)")
        return
    dev = torch.device("cuda")
    epd.warmup(dev)
    gen = torch.Generator(device=dev).manual_seed(7)
    E = 256

    w_gate = (torch.randn((E, 4096, 512), device=dev, generator=gen) * 0.04).bfloat16()
    w_down = (torch.randn((E, 512, 2048), device=dev, generator=gen) * 0.03).bfloat16()

    gate_bank = torch.empty((E, 4096, 512), dtype=torch.int8, device=dev)
    gate_scales = torch.empty((E, 4096), dtype=torch.float32, device=dev)
    down_bank = torch.empty((E, 512, 2048), dtype=torch.int8, device=dev)
    down_scales = torch.empty((E, 512), dtype=torch.float32, device=dev)
    for j in range(4):
        a, b = j * 64, (j + 1) * 64
        epd.pack_experts_h256(w_gate[a:b].reshape(-1, 512), None, False, gate_bank, gate_scales, expert_offset=a)
        epd.pack_experts_h256(w_down[a:b].reshape(-1, 2048), None, True, down_bank, down_scales, expert_offset=a)
    bank = [gate_bank, gate_scales, down_bank, down_scales]

    plain_g, plain_d = experts.plain(bank)
    for name, src_w, got_q, got_s in (
        ("gate_up", w_gate[:4], plain_g[:4], gate_scales[:4]),
        ("down", w_down[:4], plain_d[:4], down_scales[:4]),
    ):
        rot = _rotate_h256(src_w)
        ref_s = rot.abs().amax(-1).clamp_min_(1e-30).div_(127.0)
        ref_q = rot.div(ref_s[..., None]).round().clamp(-127, 127).to(torch.int8)
        scale_rel = float((got_s - ref_s).abs().max() / ref_s.abs().max().clamp_min(1e-30))
        code_max_diff = int((got_q.int() - ref_q.int()).abs().max().item())
        assert scale_rel < 1e-4, f"{name} scale mismatch: {scale_rel}"
        assert code_max_diff <= 1, f"{name} INT8 code mismatch: {code_max_diff}"

    T = 128
    x = torch.randn((T, 512), device=dev, generator=gen).bfloat16()
    ids = torch.randint(0, E, (T, 8), device=dev, generator=gen)
    wts = torch.rand((T, 8), device=dev, generator=gen)
    wts = wts / wts.sum(dim=1, keepdim=True)
    flat_e = ids.reshape(-1)
    flat_t = torch.arange(T, device=dev).repeat_interleave(8)
    flat_w = wts.reshape(-1)
    order = torch.argsort(flat_e, stable=True)
    tokens = flat_t[order].long().contiguous()
    weights = flat_w[order].float().contiguous()
    counts = torch.bincount(flat_e, minlength=E).to(torch.int32).contiguous()

    got_acc = experts.apply(bank, x, tokens, weights, counts)
    ref_acc = _reference_swiglu_experts(x, w_gate, w_down, tokens, weights, counts)
    rel_err = float((got_acc.float() - ref_acc).norm() / ref_acc.norm().clamp_min(1e-30))
    print(f"[PASS] H256 BF16 split pack + experts.apply: rel_err={rel_err:.5f}")
    assert rel_err < 0.05, f"H256 experts.apply relative error too high: {rel_err}"

    # Test INT8 input mode (split ep_h256_pack_gate_i8 / ep_h256_pack_down_i8)
    w_g_sub = w_gate[:16].reshape(-1, 512).float()
    g_s = w_g_sub.abs().amax(1).clamp_min_(1e-30).div_(127.0)
    g_q = w_g_sub.div(g_s[:, None]).round().clamp(-127, 127).to(torch.int8)
    gb_i8 = torch.empty((16, 4096, 512), dtype=torch.int8, device=dev)
    gs_i8 = torch.empty((16, 4096), dtype=torch.float32, device=dev)
    epd.pack_experts_h256(g_q, g_s, False, gb_i8, gs_i8, expert_offset=0, scale_mul=1.0)
    plain_g_i8 = experts.plain([gb_i8, gs_i8, down_bank[:16], down_scales[:16]])[0]
    deq_bf16 = plain_g[:16].float() * gate_scales[:16, :, None]
    deq_i8 = plain_g_i8.float() * gs_i8[:, :, None]
    i8_rel = float((deq_i8 - deq_bf16).norm() / deq_bf16.norm().clamp_min(1e-30))
    print(f"[PASS] H256 INT8 split pack parity vs BF16 pack: rel_err={i8_rel:.5f}")
    assert i8_rel < 0.03, f"H256 INT8 pack mismatch: {i8_rel}"


def test_gpu_batched_vs_legacy(fixtures_dir: str, bench_iters: int = 10) -> None:
    if not _cubin_available():
        print("[SKIP] test_gpu_batched_vs_legacy (no CUDA or entropack cubin)")
        return
    picked = _pick_expert_slabs(fixtures_dir, prefer_17b=True)
    if picked is None:
        print(f"[SKIP] test_gpu_batched_vs_legacy (no 64E gate/down slabs in {fixtures_dir})")
        return

    g_slabs, d_slabs, g_whats, d_whats, (g_names, d_names) = picked
    dev = torch.device("cuda")
    epd.warmup(dev)

    # 1. Batched fast path (use_int8_stage="auto") vs Milestone 1 legacy single-slab INT8 & BF16 paths
    fast_bank = experts.decode_entropack(g_slabs, d_slabs, g_whats, d_whats)
    torch.cuda.synchronize(dev)
    assert epd.last_error(dev) == 0, f"Batched decode_experts error={epd.last_error(dev)}"

    legacy_i8_bank = _legacy_decode_experts(g_slabs, d_slabs, g_whats, d_whats, int8_stage=True)
    legacy_bf_bank = _legacy_decode_experts(g_slabs, d_slabs, g_whats, d_whats, int8_stage=False)
    split_bf_bank = experts.decode_entropack(g_slabs, d_slabs, g_whats, d_whats, use_int8_stage=False)
    torch.cuda.synchronize(dev)

    # Exact bit-for-bit equality: batched INT8 vs legacy single-slab INT8
    for idx, label in ((0, "gate_bank"), (1, "gate_scales"), (2, "down_bank"), (3, "down_scales")):
        assert torch.equal(fast_bank[idx], legacy_i8_bank[idx]), f"Batched INT8 vs legacy INT8 mismatch on {label}"
        assert torch.equal(split_bf_bank[idx], legacy_bf_bank[idx]), f"Split BF16 vs legacy BF16 mismatch on {label}"

    # Check batched INT8 vs legacy BF16 (report max_qdiff & max_sdiff; assert exact or check if BF16 pre-rounding differs)
    g_qdiff = int((fast_bank[0].int() - legacy_bf_bank[0].int()).abs().max().item())
    d_qdiff = int((fast_bank[2].int() - legacy_bf_bank[2].int()).abs().max().item())
    g_srel = float(((fast_bank[1] - legacy_bf_bank[1]).abs() / legacy_bf_bank[1].abs().clamp_min(1e-30)).max().item())
    d_srel = float(((fast_bank[3] - legacy_bf_bank[3]).abs() / legacy_bf_bank[3].abs().clamp_min(1e-30)).max().item())

    # Also test low-VRAM 8 GB fallback (mock mem_get_info < 2 GB) -> must be bit-identical to fast_bank!
    with patch.object(torch.cuda, "mem_get_info", return_value=(1_000_000_000, 8_000_000_000)):
        low_vram_bank = experts.decode_entropack(g_slabs, d_slabs, g_whats, d_whats)
    torch.cuda.synchronize(dev)
    for idx, label in ((0, "gate_bank"), (1, "gate_scales"), (2, "down_bank"), (3, "down_scales")):
        assert torch.equal(low_vram_bank[idx], fast_bank[idx]), f"Low-VRAM fallback mismatch on {label}"

    # Time batched fast vs legacy BF16
    def _time_fn(fn):
        fn()
        torch.cuda.synchronize(dev)
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(bench_iters):
            _ = fn()
        ev1.record()
        torch.cuda.synchronize(dev)
        return ev0.elapsed_time(ev1) / bench_iters

    ms_fast = _time_fn(lambda: experts.decode_entropack(g_slabs, d_slabs, g_whats, d_whats))
    ms_legacy_bf = _time_fn(lambda: _legacy_decode_experts(g_slabs, d_slabs, g_whats, d_whats, int8_stage=False))
    ms_split_bf = _time_fn(lambda: experts.decode_entropack(g_slabs, d_slabs, g_whats, d_whats, use_int8_stage=False))

    print(
        f"[PASS] Batched 256E vs legacy ({g_names[0]} / {d_names[0]}): "
        f"INT8_exact=True, BF16_split_exact=True, "
        f"fast_vs_legacyBF16 max_qdiff=(g:{g_qdiff}, d:{d_qdiff}) scale_rel=(g:{g_srel:.2e}, d:{d_srel:.2e}) | "
        f"fast={ms_fast:.2f} ms ({ms_fast*576/1e3:.2f} s/step), "
        f"split_bf16={ms_split_bf:.2f} ms, legacy_bf16={ms_legacy_bf:.2f} ms "
        f"(speedup={ms_legacy_bf/ms_fast:.2f}x)"
    )
    assert max(g_qdiff, d_qdiff) <= 1, f"Unexpectedly large INT8 vs BF16 stage qdiff: gate={g_qdiff}, down={d_qdiff}"


def test_gpu_fused_vs_21b(fixtures_dir: str, bench_iters: int = 10) -> None:
    """Compare Task 21c fused rANS->int16 H256->bank pack vs 21b batched INT8 (parity, VRAM, cold & warm timing)."""
    if not _cubin_available():
        print("[SKIP] test_gpu_fused_vs_21b (no CUDA or entropack cubin)")
        return
    picked = _pick_expert_slabs(fixtures_dir, prefer_17b=True)
    if picked is None:
        print(f"[SKIP] test_gpu_fused_vs_21b (no 64E gate/down slabs in {fixtures_dir})")
        return

    g_slabs, d_slabs, g_whats, d_whats, (g_names, d_names) = picked
    dev = torch.device("cuda")
    epd.warmup(dev)

    # 1. Exact parity: fused=True vs 21b batched (fused=False)
    fused_bank = epd.decode_experts(g_slabs, d_slabs, g_whats, d_whats, fused=True)
    torch.cuda.synchronize(dev)
    assert epd.last_error(dev) == 0, f"Fused decode_experts error={epd.last_error(dev)}"

    batched_bank = epd.decode_experts(g_slabs, d_slabs, g_whats, d_whats, fused=False)
    torch.cuda.synchronize(dev)
    assert epd.last_error(dev) == 0, f"21b batched decode_experts error={epd.last_error(dev)}"

    # Also verify 21b low-VRAM fallback when fused=False
    with patch.object(torch.cuda, "mem_get_info", return_value=(1_000_000_000, 8_000_000_000)):
        low_vram_21b = epd.decode_experts(g_slabs, d_slabs, g_whats, d_whats, fused=False)
    torch.cuda.synchronize(dev)
    for idx, label in ((0, "gate_bank"), (1, "gate_scales"), (2, "down_bank"), (3, "down_scales")):
        assert torch.equal(low_vram_21b[idx], batched_bank[idx]), f"21b low-VRAM fallback mismatch on {label}"
    del low_vram_21b

    g_qdiff = int((fused_bank[0].int() - batched_bank[0].int()).abs().max().item())
    d_qdiff = int((fused_bank[2].int() - batched_bank[2].int()).abs().max().item())
    g_srel = float(((fused_bank[1] - batched_bank[1]).abs() / batched_bank[1].abs().clamp_min(1e-30)).max().item())
    d_srel = float(((fused_bank[3] - batched_bank[3]).abs() / batched_bank[3].abs().clamp_min(1e-30)).max().item())
    bit_exact = all(torch.equal(fused_bank[i], batched_bank[i]) for i in range(4))
    del fused_bank, batched_bank
    torch.cuda.empty_cache()

    assert max(g_qdiff, d_qdiff) <= 1, f"Fused vs 21b max_qdiff too high: gate={g_qdiff}, down={d_qdiff}"
    assert max(g_srel, d_srel) < 1e-5, f"Fused vs 21b scale_rel too high: gate={g_srel}, down={d_srel}"

    # 2. Peak transient VRAM delta (output bank is 768 MiB + ~4.5 MiB scales; transient = peak - base - bank)
    def _measure_transient_mb(fused_flag: bool) -> float:
        torch.cuda.empty_cache()
        torch.cuda.synchronize(dev)
        base = torch.cuda.memory_allocated(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        b = epd.decode_experts(g_slabs, d_slabs, g_whats, d_whats, fused=fused_flag)
        torch.cuda.synchronize(dev)
        peak = torch.cuda.max_memory_allocated(dev)
        bank_bytes = sum(t.numel() * t.element_size() for t in b)
        del b
        return (peak - base - bank_bytes) / (1024 ** 2)

    vram_fused_mb = _measure_transient_mb(True)
    vram_21b_mb = _measure_transient_mb(False)
    vram_saved_mb = vram_21b_mb - vram_fused_mb

    # 3. Warm L2 and Cold L2 timing side-by-side
    l2_flush = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=dev)

    def _time_mode(fused_flag: bool, cold: bool) -> float:
        _ = epd.decode_experts(g_slabs, d_slabs, g_whats, d_whats, fused=fused_flag)
        torch.cuda.synchronize(dev)
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        total_ms = 0.0
        for _ in range(bench_iters):
            if cold:
                l2_flush.zero_()
            ev0.record()
            b = epd.decode_experts(g_slabs, d_slabs, g_whats, d_whats, fused=fused_flag)
            ev1.record()
            torch.cuda.synchronize(dev)
            total_ms += ev0.elapsed_time(ev1)
            del b
        return total_ms / bench_iters

    warm_fused = _time_mode(True, cold=False)
    warm_21b = _time_mode(False, cold=False)
    cold_fused = _time_mode(True, cold=True)
    cold_21b = _time_mode(False, cold=True)
    del l2_flush
    torch.cuda.empty_cache()

    print(
        f"[PASS] Fused 21c vs 21b ({g_names[0]} / {d_names[0]}): "
        f"bit_exact={bit_exact} max_qdiff=(g:{g_qdiff}, d:{d_qdiff}) scale_rel=(g:{g_srel:.2e}, d:{d_srel:.2e}) | "
        f"transient_VRAM: fused={vram_fused_mb:.1f} MiB vs 21b={vram_21b_mb:.1f} MiB (saved {vram_saved_mb:.1f} MiB) | "
        f"warm: fused={warm_fused:.3f} ms vs 21b={warm_21b:.3f} ms ({warm_21b/warm_fused:.2f}x) | "
        f"cold: fused={cold_fused:.3f} ms ({cold_fused*576/1e3:.2f} s/step) vs 21b={cold_21b:.3f} ms ({cold_21b*576/1e3:.2f} s/step) "
        f"({cold_21b/cold_fused:.2f}x)"
    )
    assert vram_fused_mb < 64.0, f"Fused transient VRAM unexpectedly high: {vram_fused_mb:.1f} MiB"
    assert vram_saved_mb > 180.0, f"Expected >180 MiB transient VRAM savings vs 21b, got {vram_saved_mb:.1f} MiB"


def test_gpu_oracle_fixtures(fixtures_dir: str, bench_iters: int = 20) -> None:
    if not _cubin_available():
        print("[SKIP] test_gpu_oracle_fixtures (no CUDA or entropack cubin)")
        return
    fdir = Path(fixtures_dir)
    bins = sorted(fdir.glob("*.bin")) if fdir.is_dir() else []
    if not bins:
        print(f"[SKIP] test_gpu_oracle_fixtures (no .bin fixtures in {fdir})")
        return

    import entropack as ep
    from entropack.compression.compressed_tensor import CompressedTensor

    dev = torch.device("cuda")
    epd.warmup(dev)
    print(f"\n=== Oracle & Throughput Benchmark ({len(bins)} fixtures in {fdir}) ===")
    header_line = (
        f"{'fixture':<42} {'shape':<14} {'compMB':>7} {'pb':>2} {'flen':>5} {'lut':>6} {'tiles':>6} "
        f"{'max|2z+c|':>9} {'bf16':>5} {'i8':>6} {'compGB/s':>9} {'decGB/s':>9} {'ms':>7}"
    )
    print(header_line)
    print("-" * len(header_line))

    for path in bins:
        raw_bytes = path.read_bytes()
        what = epd.read(raw_bytes)
        slab = torch.frombuffer(bytearray(raw_bytes), dtype=torch.uint8).to(dev)

        ct = CompressedTensor.unpack(slab)
        cfg = ep.RawConfig() if what.compress_method == "raw" else ep.LatticeRANSConfig()
        ref = ep.decompress(ct, cfg)
        torch.cuda.synchronize(dev)

        pb = int(slab.narrow(0, *what.offsets["layout"]).view(torch.int64)[1].item()) if what.compress_method == "lattice_rans" else 0

        # BF16 decode exact oracle check
        got_bf16 = epd.decode(slab, what)
        torch.cuda.synchronize(dev)
        err_bf16 = epd.last_error(dev)
        assert err_bf16 == 0, f"{path.name}: ep_decode_bf16 error={err_bf16}"
        bf16_exact = torch.equal(got_bf16, ref)
        assert bf16_exact, f"{path.name}: BF16 mismatch vs official entropack!"

        # Inspect plan_hdr[5] (use_shlut8) from device scratch for reporting
        lut_mode = "raw"
        if what.compress_method == "lattice_rans":
            plan_hdr = epd._get_scratch(dev).narrow(0, epd.PLAN_OFFSET, epd.PLAN_BYTES).view(torch.int32)
            use_shlut8 = int(plan_hdr[5].item())
            lut_mode = "shlut8" if use_shlut8 else "wide"

        # Compatibility shim check
        assert torch.equal(epd.decompress(slab), ref), f"{path.name}: decompress() mismatch"

        # Inspect max(|2*z+c|) and test ep_decode_int8
        max_2zc = 0
        i8_status = "n/a"
        if what.compress_method == "lattice_rans":
            scales_gpu = slab.narrow(0, *what.offsets["scales"]).view(torch.float32)
            out_i8 = torch.empty((what.rows, what.cols), dtype=torch.int8, device=dev)
            out_s = torch.empty(what.rows, dtype=torch.float32, device=dev)
            epd.decode(slab, what, (out_i8, out_s))
            torch.cuda.synchronize(dev)
            err_i8 = epd.last_error(dev)
            assert err_i8 in (0, 4), f"{path.name}: ep_decode_int8 unexpected error={err_i8}"
            if err_i8 == 0:
                max_2zc = int(out_i8.int().abs().max().item())
                rebuilt = (out_i8.float() * out_s[:, None]).bfloat16()
                assert torch.equal(rebuilt, ref), f"{path.name}: INT8 reconstruction not bit-exact (max|2z+c|={max_2zc})"
                i8_status = "EXACT"
            else:
                max_2zc = int((ref.float() / (0.5 * scales_gpu[:, None])).abs().round().max().item())
                assert max_2zc >= 127, f"{path.name}: ep_decode_int8 set overflow error=4 but max|2z+c|~{max_2zc}"
                i8_status = f"ovf({err_i8})"

        out_bench = torch.empty_like(got_bf16)
        for _ in range(3):
            epd.decode(slab, what, out_bench)
        torch.cuda.synchronize(dev)
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(bench_iters):
            epd.decode(slab, what, out_bench)
        ev1.record()
        torch.cuda.synchronize(dev)
        ms = ev0.elapsed_time(ev1) / bench_iters
        comp_gbps = len(raw_bytes) / (ms * 1e6)
        dec_gbps = (got_bf16.numel() * 2) / (ms * 1e6)

        print(
            f"{path.name:<42} {str(what.shape):<14} {len(raw_bytes)/1e6:7.2f} {pb:2d} {what.freq_len:5d} "
            f"{lut_mode:>6} {what.num_tiles:6d} {max_2zc:9d} {'OK' if bf16_exact else 'FAIL':>5} {i8_status:>6} "
            f"{comp_gbps:9.1f} {dec_gbps:9.1f} {ms:7.3f}"
        )


def test_gpu_zero_cpu_sync(fixtures_dir: str) -> None:
    if not _cubin_available():
        print("[SKIP] test_gpu_zero_cpu_sync (no CUDA or entropack cubin)")
        return
    fdir = Path(fixtures_dir)
    bins = sorted(fdir.glob("*.bin")) if fdir.is_dir() else []
    if not bins:
        print(f"[SKIP] test_gpu_zero_cpu_sync (no .bin fixtures in {fdir})")
        return

    dev = torch.device("cuda")
    epd.warmup(dev)
    raw_bytes = bins[0].read_bytes()
    what = epd.read(raw_bytes)
    slab = torch.frombuffer(bytearray(raw_bytes), dtype=torch.uint8).to(dev)
    ref = epd.decode(slab, what)
    torch.cuda.synchronize(dev)

    out_buf = torch.zeros_like(ref)
    scratch = torch.empty(epd.scratch_bytes(what), dtype=torch.uint8, device=dev)

    stream = torch.cuda.Stream(device=dev)
    with torch.cuda.stream(stream):
        epd.decode(slab, what, out_buf, scratch=scratch)
    stream.synchronize()
    out_buf.zero_()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        epd.decode(slab, what, out_buf, scratch=scratch)
    out_buf.zero_()
    graph.replay()
    torch.cuda.synchronize(dev)
    assert torch.equal(out_buf, ref), "CUDA Graph replay output differed from eager decode!"
    print(f"[PASS] Zero-CPU-sync CUDA Graph capture & replay verified on {bins[0].name}")


def bench_gpu_overlap(fixtures_dir: str, heads: int = 16) -> None:
    """Empirical benchmark: serial vs 2-stream overlapped decode_experts + experts.add_head."""
    if not _cubin_available():
        print("[SKIP] bench_gpu_overlap (no CUDA or entropack cubin)")
        return
    picked = _pick_expert_slabs(fixtures_dir, prefer_17b=True)
    if picked is None:
        print(f"[SKIP] bench_gpu_overlap (no 64E gate/down slabs in {fixtures_dir})")
        return

    from engine import kernels as k
    from engine.layout import HEADS, ROUTE_SCALE

    g_slabs, d_slabs, g_whats, d_whats, (g_names, d_names) = picked
    dev = torch.device("cuda")
    epd.warmup(dev)
    H = min(heads, HEADS)

    print(f"\n=== Serial vs 2-Stream Overlap Benchmark ({g_names[0]} / {d_names[0]}, {H} heads/layer) ===")
    cols_hdr = (
        f"{'resolution':<18} {'T':>6} {'dec_ms':>7} {'app_ms':>7} {'ser_ms':>7} {'ovl_ms':>7} "
        f"{'ser_s':>6} {'ovl_s':>6} {'save_s':>6} {'vram+MB':>8} {'exact':>6}"
    )
    print(cols_hdr)
    print("-" * len(cols_hdr))

    configs = (
        ("896x512", 18_400, [18_000, 350, 50]),
        ("1280x720", 61_400, [60_800, 500, 100]),
    )
    for label, T, sizes in configs:
        torch.cuda.empty_cache()
        gen = torch.Generator(device=dev).manual_seed(11)
        src_init = torch.randn((T, HEADS, 512), device=dev, generator=gen).bfloat16()
        router = (torch.randn((HEADS * 256, 512), device=dev, generator=gen) / 16).bfloat16()
        bias = torch.randn((HEADS * 256,), device=dev, generator=gen) / 10
        tok, wt, cnt = k.route_all(src_init, router, bias, ROUTE_SCALE)
        del router, bias

        # Warmup both kernels & allocator
        warm_bank = experts.decode_entropack(g_slabs, d_slabs, g_whats, d_whats)
        warm_src = src_init.clone()
        experts.add_head(warm_bank, warm_src, 0, tok[0], wt[0], cnt[0], sizes)
        torch.cuda.synchronize(dev)

        # 1. Decode-only ms/head
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(H):
            b = experts.decode_entropack(g_slabs, d_slabs, g_whats, d_whats)
            del b
        ev1.record()
        torch.cuda.synchronize(dev)
        dec_ms = ev0.elapsed_time(ev1) / H

        # 2. add_head-only ms/head (reusing warm_bank)
        ev0.record()
        for h in range(H):
            experts.add_head(warm_bank, warm_src, h, tok[h], wt[h], cnt[h], sizes)
        ev1.record()
        torch.cuda.synchronize(dev)
        app_ms = ev0.elapsed_time(ev1) / H
        del warm_bank, warm_src
        torch.cuda.empty_cache()

        # 3. Serial: decode head h -> add_head head h
        src_serial = src_init.clone()
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        ev0.record()
        for h in range(H):
            bank = experts.decode_entropack(g_slabs, d_slabs, g_whats, d_whats)
            experts.add_head(bank, src_serial, h, tok[h], wt[h], cnt[h], sizes)
            del bank
        ev1.record()
        torch.cuda.synchronize(dev)
        ser_ms = ev0.elapsed_time(ev1) / H
        ser_peak_mb = torch.cuda.max_memory_allocated(dev) / (1024 ** 2)

        # 4. 2-stream overlap: decode head h+1 on side stream while add_head runs head h
        src_overlap = src_init.clone()
        decode_stream = torch.cuda.Stream(device=dev)
        compute_stream = torch.cuda.current_stream(dev)
        scratch_dec = torch.empty(epd.SCRATCH_BYTES, dtype=torch.uint8, device=dev)
        ready = [torch.cuda.Event() for _ in range(H)]
        done = [torch.cuda.Event() for _ in range(H)]
        banks: list[list[torch.Tensor] | None] = [None] * H

        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        ev0.record(compute_stream)
        with torch.cuda.stream(decode_stream):
            banks[0] = experts.decode_entropack(g_slabs, d_slabs, g_whats, d_whats, scratch=scratch_dec)
            ready[0].record(decode_stream)
        for h in range(H):
            if h + 1 < H:
                with torch.cuda.stream(decode_stream):
                    if h - 1 >= 0:
                        decode_stream.wait_event(done[h - 1])
                    banks[h + 1] = experts.decode_entropack(g_slabs, d_slabs, g_whats, d_whats, scratch=scratch_dec)
                    ready[h + 1].record(decode_stream)
            compute_stream.wait_event(ready[h])
            cur_bank = banks[h]
            assert cur_bank is not None
            for t in cur_bank:
                t.record_stream(compute_stream)
            experts.add_head(cur_bank, src_overlap, h, tok[h], wt[h], cnt[h], sizes)
            done[h].record(compute_stream)
            banks[h] = None
        ev1.record(compute_stream)
        torch.cuda.synchronize(dev)
        ovl_ms = ev0.elapsed_time(ev1) / H
        ovl_peak_mb = torch.cuda.max_memory_allocated(dev) / (1024 ** 2)

        bit_exact = torch.equal(src_overlap[:, :H], src_serial[:, :H])
        ser_s = ser_ms * 576.0 / 1e3
        ovl_s = ovl_ms * 576.0 / 1e3
        vram_delta = ovl_peak_mb - ser_peak_mb
        print(
            f"{label:<18} {T:6d} {dec_ms:7.2f} {app_ms:7.2f} {ser_ms:7.2f} {ovl_ms:7.2f} "
            f"{ser_s:6.2f} {ovl_s:6.2f} {ser_s - ovl_s:6.2f} {vram_delta:+8.1f} {'YES' if bit_exact else 'NO':>6}"
        )
        assert bit_exact, f"2-stream overlap output differed from serial at {label}!"
        del src_init, src_serial, src_overlap, tok, wt, cnt, scratch_dec
        torch.cuda.empty_cache()


def _read_safetensors_header(path: str) -> tuple[dict, int]:
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n).decode("utf-8"))
    return header, 8 + n


def test_gpu_full_shards(shard_paths: list[str], *, use_int8_stage: bool | str = "auto") -> None:
    if not shard_paths:
        return
    if not _cubin_available():
        print("[SKIP] test_gpu_full_shards (no CUDA or entropack cubin)")
        return
    assert "cupy" not in sys.modules, "cupy must not be imported in zero-cupy shard test!"
    assert "entropack" not in sys.modules, "entropack must not be imported in zero-cupy shard test!"

    dev = torch.device("cuda")
    epd.warmup(dev)
    tensor_loc: dict[str, tuple[str, int, int]] = {}
    for sp in shard_paths:
        hdr, data_start = _read_safetensors_header(sp)
        for key, info in hdr.items():
            if key == "__metadata__":
                continue
            a, b = info["data_offsets"]
            tensor_loc[key] = (sp, data_start + a, b - a)

    gate_prefixes = sorted({k.rsplit(".ep_slab_", 1)[0] for k in tensor_loc if ".W_gate_up.ep_slab_000" in k})
    assert gate_prefixes, f"No .W_gate_up.ep_slab_000 slabs found in {shard_paths}"

    def _load_slab(key: str) -> tuple[torch.Tensor, epd.SlabInfo]:
        sp, offset, size = tensor_loc[key]
        with open(sp, "rb") as f:
            f.seek(offset)
            raw = f.read(size)
        what = epd.read(raw)
        return torch.frombuffer(bytearray(raw), dtype=torch.uint8).to(dev), what

    tested_heads = 0
    total_ms = 0.0
    for gate_prefix in gate_prefixes[:2]:
        down_prefix = gate_prefix.replace(".W_gate_up", ".W_down")
        for h in range(16):
            g_keys = [f"{gate_prefix}.ep_slab_{4 * h + j:03d}" for j in range(4)]
            d_keys = [f"{down_prefix}.ep_slab_{4 * h + j:03d}" for j in range(4)]
            if not all(k in tensor_loc for k in g_keys + d_keys):
                continue
            g_loaded = [_load_slab(k) for k in g_keys]
            d_loaded = [_load_slab(k) for k in d_keys]
            g_slabs, g_whats = zip(*g_loaded)
            d_slabs, d_whats = zip(*d_loaded)

            torch.cuda.synchronize(dev)
            ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            ev0.record()
            bank = experts.decode_entropack(g_slabs, d_slabs, g_whats, d_whats, use_int8_stage=use_int8_stage)
            ev1.record()
            torch.cuda.synchronize(dev)
            ms = ev0.elapsed_time(ev1)
            assert epd.last_error(dev) == 0, f"Decode error on {gate_prefix} head {h}"
            assert tuple(bank[0].shape) == (256, 4096, 512) and bank[0].dtype == torch.int8
            assert tuple(bank[1].shape) == (256, 4096) and torch.isfinite(bank[1]).all()
            assert tuple(bank[2].shape) == (256, 512, 2048) and bank[2].dtype == torch.int8
            assert tuple(bank[3].shape) == (256, 512) and torch.isfinite(bank[3]).all()
            tested_heads += 1
            total_ms += ms
            del bank
            if tested_heads >= 4:
                break
        if tested_heads >= 4:
            break

    assert "cupy" not in sys.modules and "entropack" not in sys.modules
    assert tested_heads > 0, "No complete 256-expert head found across provided shards"
    print(f"[PASS] Full-shard zero-cupy smoke: {tested_heads} heads, avg {total_ms / tested_heads:.2f} ms/head (int8_stage={use_int8_stage})")


def run_cpu_tests() -> None:
    test_read_lattice_rans_basic()
    test_read_unpadded_cols()
    test_scratch_layout_and_optional_header_hints()
    test_auto_int8_stage_resolution()
    test_read_and_decode_raw_cpu()
    test_read_error_cases()
    test_static_zero_sync_and_no_forbidden_imports()
    test_arg_marshaling_grid_and_experts_wrapper()
    test_batched_kernel_abi_mock()
    test_fused_kernel_abi_and_boundary_math_cpu()
    print("[PASS] All EntroPack CPU unit tests passed")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="EntroPack decoder CPU & GPU test suite")
    parser.add_argument("--fixtures", default="", help="Directory of .bin oracle fixtures")
    parser.add_argument("--shard1", default=None)
    parser.add_argument("--shard2", default=None)
    parser.add_argument("--shard3", default=None)
    parser.add_argument("--shard4", default=None)
    parser.add_argument("--shards", nargs="*", default=[], help="Additional safetensors shard paths")
    parser.add_argument("--bench-iters", type=int, default=20)
    parser.add_argument("--bench-overlap", action="store_true", help="Benchmark serial vs 2-stream overlap")
    parser.add_argument("--int8-stage", default="auto", choices=("auto", "true", "false"), help="Stage mode for full-shard test")
    parser.add_argument("--cpu-only", action="store_true", help="Run CPU unit tests only")
    args = parser.parse_args(argv)

    run_cpu_tests()
    if args.cpu_only:
        return 0

    stage_mode: bool | str = "auto" if args.int8_stage == "auto" else (args.int8_stage == "true")
    shard_paths = [s for s in (args.shard1, args.shard2, args.shard3, args.shard4, *args.shards) if s]
    if shard_paths:
        # Run full-shard zero-cupy test BEFORE oracle imports upstream entropack/cupy!
        test_gpu_full_shards(shard_paths, use_int8_stage=stage_mode)
    test_gpu_h256_pack_and_experts_apply()
    test_gpu_zero_cpu_sync(args.fixtures)
    test_gpu_batched_vs_legacy(args.fixtures, bench_iters=min(args.bench_iters, 10))
    test_gpu_fused_vs_21b(args.fixtures, bench_iters=min(args.bench_iters, 10))
    if args.bench_overlap:
        bench_gpu_overlap(args.fixtures)
    test_gpu_oracle_fixtures(args.fixtures, bench_iters=args.bench_iters)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
