"""Per-clip cancellation between denoising steps: pure-Python controller/HTTP/preview/zero-overhead tests plus full PyTorch
bit-exact no-stop equivalence and cancellation tests for steps.sample, Session (several prompts, references, Small Steps,
Parts, multi-group, OOM retry) and Run Together.
Run standalone (no folder argument needed): python tests/test_cancel_clip.py [OPTIONAL_LOADER_FOLDER]"""
import asyncio
import contextlib
import gc
import io
import json
import logging
import os
import sys
import tempfile
import threading
import types
from types import SimpleNamespace as N

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

try:
    import torch as _torch_check  # noqa: F401
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    sys.modules.setdefault("torch", N(nn=N(Module=object)))
    sys.modules.setdefault("safetensors", types.ModuleType("safetensors"))
    sys.modules.setdefault("safetensors.torch", N(load_file=None))

from engine import cancel as C
from engine.cancel import (
    CANCEL_ROUTE,
    CLIPS_EVENT,
    ClipCancel,
    active_cancel,
    active_runs,
    cancel_clip,
    handle_cancel_request,
    register_routes,
)
from engine.preview import Player


# ==============================================================================
# Part 1: Pure-Python tests (run with or without PyTorch)
# ==============================================================================

def test_clip_cancel_lifecycle():
    before = set(active_runs())
    ctl = ClipCancel(3)
    assert ctl.run_id and ctl.total == 3 and not ctl.closed
    assert not ctl.pending() and not ctl.stopped and not ctl.registered
    assert ctl.run_id not in active_runs()

    with ctl:
        assert ctl.registered and ctl.run_id in active_runs()
        assert active_cancel() is ctl
        assert not ctl.pending() and not ctl.stopped
        code, body = cancel_clip(ctl.run_id, 1)
        assert code == 200 and body["ok"] and body["status"] == "cancelling" and body["clip_index"] == 1
        assert ctl.pending() and not ctl.stopped
        # idempotent while pending
        code2, body2 = cancel_clip(ctl.run_id, 1)
        assert code2 == 200 and body2["ok"] and body2.get("already") is True and body2["status"] == "cancelling"
        # consume at step 2
        assert ctl.take([0, 1, 2], 2) == [1]
        assert not ctl.pending() and ctl.stopped and ctl.cancelled == {1: 2}
        # idempotent after cancelled
        code3, body3 = cancel_clip(ctl.run_id, 1)
        assert code3 == 200 and body3["ok"] and body3.get("already") is True and body3["status"] == "cancelled"
        # already-finished clip -> 404
        ctl.mark_done([0])
        code4, body4 = cancel_clip(ctl.run_id, 0)
        assert code4 == 404 and not body4["ok"]
        # out-of-range -> 404
        assert cancel_clip(ctl.run_id, -1)[0] == 404
        assert cancel_clip(ctl.run_id, 3)[0] == 404
        assert cancel_clip(ctl.run_id, 99)[0] == 404

    assert ctl.closed and not ctl.registered and ctl.run_id not in active_runs() and active_cancel() is None
    assert cancel_clip(ctl.run_id, 2)[0] == 404
    assert set(active_runs()) == before

    # cleanup in finally on exception
    ctl2 = ClipCancel(2)
    try:
        with ctl2:
            assert ctl2.run_id in active_runs()
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    assert ctl2.closed and not ctl2.registered and ctl2.run_id not in active_runs() and active_cancel() is None
    print("pure-python: ClipCancel lifecycle and finally cleanup OK")


def test_zero_work_when_unused():
    """As long as nobody presses the cross, all hot-path cancel checks short-circuit with zero work."""
    ctl = ClipCancel(4)
    assert not ctl.pending() and not ctl.stopped and not ctl.requested and not ctl.cancelled
    assert ctl.take([0, 1, 2, 3], 1) == []
    clips, seeds = ["a", "b", "c"], [1, 2, 3]
    grp = C.Group(None, 0, clips, seeds, 3, None, [], lambda *a: None)
    assert grp.use() is None and grp.pos is None and not grp.requested
    grp2 = C.Group(ctl, 0, clips, seeds, 3, None, [], lambda *a: None)
    assert grp2.pos is None and not grp2.requested and grp2.index(2) == 2 and isinstance(grp2.indices(), range)
    print("pure-python: zero-work fast path when unused OK")


def test_http_contract_and_routes():
    # bad inputs -> 400
    for bad in (None, [], "abc", {}, {"run_id": "", "clip_index": 0}, {"run_id": 123, "clip_index": 0},
                {"run_id": "abc", "clip_index": "1"}, {"run_id": "abc", "clip_index": True}, {"run_id": "abc"}):
        code, body = handle_cancel_request(bad)
        assert code == 400 and not body["ok"], (bad, code, body)

    # unknown run_id -> 404
    code, body = handle_cancel_request({"run_id": "nonexistent_run", "clip_index": 0})
    assert code == 404 and not body["ok"]

    # route registration with mocked PromptServer + aiohttp.web (safe when real aiohttp is absent)
    registered = {}

    class FakeRoutes:
        def post(self, path):
            def deco(fn):
                registered[path] = fn
                return fn
            return deco

    fake_server = N(routes=FakeRoutes())
    fake_aiohttp = types.ModuleType("aiohttp")
    fake_web = types.ModuleType("aiohttp.web")
    fake_web.json_response = lambda data, status=200: N(status=status, data=data)
    fake_aiohttp.web = fake_web

    saved_aiohttp = sys.modules.get("aiohttp")
    saved_web = sys.modules.get("aiohttp.web")
    if saved_aiohttp is None:
        sys.modules["aiohttp"] = fake_aiohttp
        sys.modules["aiohttp.web"] = fake_web
    try:
        assert register_routes(None) is False
        assert register_routes(N()) is False
        assert register_routes(fake_server) is True
        assert CANCEL_ROUTE in registered
        # idempotent: second call does not re-register
        assert register_routes(fake_server) is False

        handler = registered[CANCEL_ROUTE]

        class FakeRequest:
            def __init__(self, payload, fail=False):
                self._payload, self._fail = payload, fail

            async def json(self):
                if self._fail:
                    raise ValueError("bad json")
                return self._payload

        async def exercise():
            with ClipCancel(3) as ctl:
                r1 = await handler(FakeRequest({"run_id": ctl.run_id, "clip_index": 2}))
                r2 = await handler(FakeRequest({"run_id": ctl.run_id, "clip_index": 9}))
                r3 = await handler(FakeRequest(None, fail=True))
                return r1, r2, r3, ctl

        r1, r2, r3, ctl = asyncio.run(exercise())

        def unpack(r):
            if hasattr(r, "data"):
                return r.status, r.data
            return r.status, json.loads(r.text)

        s1, d1 = unpack(r1)
        s2, d2 = unpack(r2)
        s3, d3 = unpack(r3)
        assert s1 == 200 and d1["ok"] and d1["clip_index"] == 2 and d1["run_id"] == ctl.run_id
        assert s2 == 404 and not d2["ok"]
        assert s3 == 400 and not d3["ok"]
        assert 2 in ctl.requested
    finally:
        if saved_aiohttp is None:
            sys.modules.pop("aiohttp", None)
            sys.modules.pop("aiohttp.web", None)
    print("pure-python: HTTP route registration and JSON contract OK")


def test_thread_safety():
    ctl = ClipCancel(16)
    errors = []
    with ctl:
        def requester(tid):
            try:
                for i in range(16):
                    if i % 2 == tid % 2:
                        cancel_clip(ctl.run_id, i)
                    ctl.state(node_id="n1")
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=requester, args=(t,)) for t in range(8)]
        for t in threads:
            t.start()
        dropped = []
        active = list(range(16))
        for step in range(1, 5):
            newly = ctl.take(active, step)
            dropped.extend(newly)
            active = [i for i in active if i not in set(newly)]
        for t in threads:
            t.join()
        newly = ctl.take(active, 5)
        dropped.extend(newly)
        active = [i for i in active if i not in set(newly)]
    assert not errors, errors
    assert sorted(dropped) == list(range(16)) and not active
    print("pure-python: concurrent thread safety OK")


def test_player_preview_events_and_no_stop_byte_exact():
    events = []
    fake_server = N(send_sync=lambda kind, data, *a: events.append((kind, data)))
    rng = np.random.default_rng(7)
    bright = np.full((6, 48, 80, 3), 210, dtype=np.uint8)
    other = rng.integers(120, 240, (6, 48, 80, 3), dtype=np.uint8)

    def jpeg_bytes(img):
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=95)
        return buf.getvalue()

    # Baseline Player without entering cancel context
    p_base = Player(None, many=3)
    p_base.films = {0: [(bright, 12.)], 1: [(bright, 12.)], 2: [(other, 12.)]}
    base_bytes = [jpeg_bytes(p_base._picture(t)) for t in (0.01, 0.10, 0.25)]

    # Active Player with ClipCancel attached, nobody pressing the cross -> byte-exact & films untouched
    p = Player("node_42", many=3)
    p.server = fake_server
    with p:
        assert p.cancel.run_id in active_runs() and active_cancel() is p.cancel
        assert not p.cancel.pending() and not p.cancel.stopped
        assert events and events[-1][0] == CLIPS_EVENT
        ev0 = events[-1][1]
        assert ev0["run_id"] == p.cancel.run_id and ev0["node_id"] == "node_42"
        assert ev0["total"] == 3 and ev0["columns"] == 2 and ev0["rows"] == 2 and not ev0["done"]
        assert [c["status"] for c in ev0["clips"]] == ["active", "active", "active"]

        p.films = {0: [(bright, 12.)], 1: [(bright, 12.)], 2: [(other, 12.)]}
        got_bytes = [jpeg_bytes(p._picture(t)) for t in (0.01, 0.10, 0.25)]
        assert got_bytes == base_bytes, "no-stop preview bytes differed!"
        assert p.films[1][0][0] is bright and not p.cancel._dimmed

        img_before = p._picture(0.1)
        assert img_before.size == (160, 96)
        assert np.asarray(img_before)[10, 120, 0] == 210

        # Now press the cross on clip 1
        code, body = cancel_clip(p.cancel.run_id, 1)
        assert code == 200 and body["status"] == "cancelling"
        assert events[-1][1]["clips"][1]["status"] == "cancelling"

        assert p.cancel.take([0, 1, 2], 1) == [1]
        assert events[-1][1]["clips"][1]["status"] == "cancelled"
        assert p.cancel.stopped and 1 in p.cancel._dimmed

        img_after = p._picture(0.2)
        assert img_after.size == (160, 96)  # grid dimensions stay stable; surviving clips do not jump
        arr_after = np.asarray(img_after)
        assert arr_after[10, 40, 0] == 210   # slot 0 still bright
        assert arr_after[10, 120, 0] == 70   # slot 1 dimmed (210 // 3) and frozen
        assert arr_after[60, 40, 0] >= 120   # slot 2 still bright in bottom-left

    # on exit: unregistered + done=True event emitted
    assert p.cancel.run_id not in active_runs() and active_cancel() is None
    assert events[-1][0] == CLIPS_EVENT and events[-1][1]["done"] is True
    assert p.drawn == ([], {})

    # single-clip player emits no events and does not register in active_runs
    single_events = []
    p1 = Player("node_single", many=1)
    p1.server = N(send_sync=lambda kind, data, *a: single_events.append((kind, data)))
    with p1:
        assert p1.cancel.run_id not in active_runs()
    assert not single_events
    print("pure-python: Player events, no-stop byte-exact preview, dimmed cell and grid stability OK")


def test_stop_clip_js_contract():
    js_path = os.path.join(ROOT, "web", "stop_clip.js")
    assert os.path.isfile(js_path), "web/stop_clip.js is missing"
    src = open(js_path, encoding="utf-8").read()
    assert CANCEL_ROUTE in src, f"{CANCEL_ROUTE} missing from web/stop_clip.js"
    assert CLIPS_EVENT in src, f"{CLIPS_EVENT} missing from web/stop_clip.js"
    assert "run_id" in src and "clip_index" in src
    assert "MAGI2Home.StopClip" in src
    print("pure-python: web/stop_clip.js contract OK")


# ==============================================================================
# Part 2: Full PyTorch tests (bit-exact no-stop proof + full cancel matrix)
# ==============================================================================

def _make_fake_experts_folder(root):
    import torch
    heads, sizes = 96, [4096, 8192, 8192]
    os.makedirs(root, exist_ok=True)
    with open(os.path.join(root, "planes.bin"), "wb") as f:
        f.truncate(heads * 256 * sum(sizes))
        for p, size in enumerate(sizes):
            for k in range(heads):
                for e in range(256):
                    for step in (0, .25, .5, .75, 1):
                        f.seek(256 * (k * sum(sizes) + sum(sizes[:p])) + e * size + 4 * int(step * (size // 4 - 1)))
                        f.write((e + 1000 * p + 10000 * k).to_bytes(4, "little"))
    torch.arange(heads * 4096, dtype=torch.int64).to(torch.uint8).numpy().tofile(os.path.join(root, "side.bin"))
    with open(os.path.join(root, "index.json"), "w") as f:
        json.dump({"heads": heads, "pieces": sizes, "levels": {"1": [0], "2": [1], "4": [1, 2]}, "side_bytes": 4096, "files": ["planes.bin"]}, f)


def run_torch_tests(folder=None):
    import torch
    import tests.fake_card  # noqa: F401
    from engine import loader as L, model as M, parts as PartsMod, references as R, report as Rep, session, settings as S, small as SmallMod, steps, together as T
    from engine.layout import lengths, noise as seeded

    torch.set_num_threads(2)

    # ---- 2A. Direct steps.sample() tests + bit-exact no-stop proof
    class IndepModel:
        """Each clip's velocity depends ONLY on its own clip id & state, so surviving clips match alone bit-for-bit."""
        def __init__(self):
            self.history = []

        def step(self, clips, states, tv, ta, plan, loader, tick):
            self.history.append([c.tag for c in clips])
            tick()
            return [(0.25 * v + c.bias, 0.25 * a - c.bias) for c, (v, a) in zip(clips, states)]

    def make_clip(tag, bias, frames=None, sound=None):
        g = torch.Generator().manual_seed(100 + tag)
        return N(
            tag=tag,
            bias=bias,
            grid=(2, 3, 4),
            frames=frames or {},
            sound=sound,
            video=torch.randn(48, 2, 3, 4, generator=g),
            audio=torch.randn(5, 64, generator=g),
        )

    levels4 = steps.schedule(4)

    # Bit-exact no-stop equivalence for steps.sample (with Player + ClipCancel attached vs bare)
    drop_calls = [0]
    orig_drop = C.drop

    def spy_drop(*a, **k):
        drop_calls[0] += 1
        return orig_drop(*a, **k)

    C.drop = spy_drop
    try:
        torch.manual_seed(1234)
        m_bare = IndepModel()
        out_bare = steps.sample(m_bare, None, None, [make_clip(0, 0.1), make_clip(1, 0.2), make_clip(2, 0.3)], levels4)
        rng_bare = torch.get_rng_state()

        torch.manual_seed(1234)
        m_ctl = IndepModel()
        with Player("node_eq", many=3):
            out_ctl = steps.sample(m_ctl, None, None, [make_clip(0, 0.1), make_clip(1, 0.2), make_clip(2, 0.3)], levels4)
        rng_ctl = torch.get_rng_state()
    finally:
        C.drop = orig_drop

    assert drop_calls[0] == 0, f"C.drop ran without a stop: {drop_calls[0]}"
    assert m_ctl.history == m_bare.history == [[0, 1, 2]] * 4
    assert torch.equal(rng_ctl, rng_bare)
    assert len(out_ctl) == len(out_bare) == 3
    for a, b in zip(out_ctl, out_bare):
        assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    print("torch: bit-exact no-stop equivalence for steps.sample OK (0 cancel calls)")

    # baseline: clips 0 and 2 alone
    ref_out = steps.sample(IndepModel(), None, None, [make_clip(0, 0.1), make_clip(2, 0.3)], levels4)

    # cancel clip 1 after step 1 using ClipCancel handle
    m = IndepModel()
    ctl = ClipCancel(3)
    captured_logs = []

    class CaptureHandler(logging.Handler):
        def emit(self, record):
            captured_logs.append(record.getMessage())

    handler = CaptureHandler()
    C.log.addHandler(handler)
    old_level = C.log.level
    C.log.setLevel(logging.INFO)
    try:
        def after_cancel(step_idx, clean):
            if step_idx == 0:
                code, resp = cancel_clip(ctl.run_id, 1)
                assert code == 200 and resp["ok"]

        with ctl:
            out = steps.sample(m, None, None, [make_clip(0, 0.1), make_clip(1, 0.2), make_clip(2, 0.3)], levels4, after=after_cancel, cancel=ctl)
    finally:
        C.log.removeHandler(handler)
        C.log.setLevel(old_level)

    assert ctl.run_id not in active_runs()
    assert m.history == [[0, 1, 2], [0, 2], [0, 2], [0, 2]], m.history
    assert len(out) == 2
    for got, want in zip(out, ref_out):
        assert torch.equal(got[0], want[0]) and torch.equal(got[1], want[1])
    assert any("Clip 2 stopped after step 1. The others go on." in line for line in captured_logs), captured_logs
    print("torch: steps.sample mid-run cancel via ClipCancel + exact alignment OK")

    # cancel via active Player run_id (HTTP handle_cancel_request)
    m_p = IndepModel()
    with Player("node_99", many=3) as player:
        def after_http(step_idx, clean):
            if step_idx == 0:
                code, resp = handle_cancel_request({"run_id": player.cancel.run_id, "clip_index": 1})
                assert code == 200 and resp["ok"]

        out_p = steps.sample(m_p, None, None, [make_clip(0, 0.1), make_clip(1, 0.2), make_clip(2, 0.3)], levels4, after=after_http)
    assert m_p.history == [[0, 1, 2], [0, 2], [0, 2], [0, 2]] and not active_runs()
    for got, want in zip(out_p, ref_out):
        assert torch.equal(got[0], want[0]) and torch.equal(got[1], want[1])
    print("torch: steps.sample cancel via active Player + HTTP handler OK")

    # cancel ALL clips -> clean InterruptProcessingException
    m_all = IndepModel()
    ctl_all = ClipCancel(2)
    raised = None
    try:
        with ctl_all:
            steps.sample(
                m_all, None, None,
                [make_clip(0, 0.1), make_clip(1, 0.2)],
                levels4,
                after=lambda i, _: (ctl_all.cancel(0), ctl_all.cancel(1)) if i == 0 else None,
                cancel=ctl_all,
            )
    except Exception as e:
        raised = e
    assert raised is not None and type(raised).__name__ == "InterruptProcessingException", raised
    assert m_all.history == [[0, 1]] and ctl_all.run_id not in active_runs()

    # cancel ALL clips before step 1 -> 0 steps executed + InterruptProcessingException
    m_zero = IndepModel()
    ctl_zero = ClipCancel(2)
    ctl_zero.cancel(0)
    ctl_zero.cancel(1)
    raised0 = None
    try:
        with ctl_zero:
            steps.sample(m_zero, None, None, [make_clip(0, 0.1), make_clip(1, 0.2)], levels4, cancel=ctl_zero)
    except Exception as e:
        raised0 = e
    assert raised0 is not None and type(raised0).__name__ == "InterruptProcessingException"
    assert m_zero.history == [] and ctl_zero.run_id not in active_runs()
    print("torch: steps.sample cancel-all -> InterruptProcessingException OK")

    # ---- 2B. Full Session + Small Steps + References + Parts + Multi-Group + OOM Retry + Run Together
    with tempfile.TemporaryDirectory(prefix="magi2_cancel_test_") as tmp:
        root = folder or tmp
        if not os.path.exists(os.path.join(root, "index.json")):
            _make_fake_experts_folder(root)

        # Configure the same lightweight CPU stand-ins as tests/test_together.py
        for name in ("empty_cache", "synchronize", "reset_peak_memory_stats"):
            setattr(torch.cuda, name, lambda *a: None)
        torch.cuda.device = lambda d: contextlib.nullcontext()
        torch.cuda.max_memory_reserved = torch.cuda.max_memory_allocated = lambda: 0
        torch.cuda.mem_get_info, torch.cuda.host_memory_stats = lambda d: (int(32e9), int(34e9)), lambda: {}
        torch.cuda.memory_reserved = torch.cuda.memory_allocated = lambda d: 0
        torch.cuda.get_device_capability = lambda *a: (12, 0)
        torch.cuda.get_device_properties = lambda d: N(name="Fake", multi_processor_count=170, major=12, minor=0)
        torch.cuda.get_per_process_memory_fraction = lambda d: 5e8
        torch.cuda.set_per_process_memory_fraction = lambda x, d: None

        L.UNIT, L.HEADS, T.UNIT = 4096, 96, 4096
        LAYERS, D = 8, M.WIDTH
        M.LAYERS = session.LAYERS = T.LAYERS = S.LAYERS = LAYERS
        index = L.read_index(root)
        S.check_card, S.check_experts, S.disk_speed, S.slower = lambda d: None, lambda f: index, lambda f: 7., lambda d: 1.
        S.check_trunk, S.layer_sizes, S.check_ram, S.CardLimit = lambda p: "trunk", lambda f: [1] * LAYERS, lambda *a, **k: None, lambda *a: contextlib.nullcontext()
        S.free_ram_gb = S.settled_ram_gb = lambda *a: 60.
        S.split_ram = lambda ram, disk, index, away, clips=1: (.04, 0.)
        S.choose_card = lambda asked, tokens, file, index, device, extra=0., *a, **k: (.02, [])
        error = torch.tensor([[.28] * 96, [.115] * 96, [.04] * 96])
        weight = torch.rand(6, 3, generator=torch.Generator().manual_seed(3))
        session.make_plan = T.make_plan = lambda index, budget, least=None, kind=L.Plan: kind([1., 2., 4.], error, weight, budget, None, least)

        g_rng = torch.Generator().manual_seed(1)
        rand = lambda *shape: torch.randn(shape, generator=g_rng)

        def mix(s, last=None, nxt=None, sizes=None, first=None):
            if last:
                for out, post, res in filter(None, (first, last)):
                    s[:, :D] += out * post[:, :1]
                    s[:, D:2 * D] += out * res[:, :1]
            if nxt is None:
                return None
            x = s[:, :D] + .5 * s[:, D:2 * D] + (first[0] * first[1][:, :1] if first and not last else 0)
            return x * nxt[0], s[:, :4].tanh(), s[:, 4:20].tanh()

        def attention(layer, x, c):
            x.copy_(torch.tanh(x + x.mean(0) + c.rope[:, :1] * layer.i))

        def feed_forward(layer, x, sizes):
            return x.sin(), torch.cat((x, x[:, :M.HEADS * 512 - D]), 1).clone() if layer.moe else None

        def mm8(q, scale, w, dst=None, out=None, bm=None):
            out += q[:, :D] * w

        def decode_planes(data, where, level, side):
            words, out = data.view(torch.int32), torch.zeros(256)
            for n, pieces in {1: (0,), 2: (1,), 4: (1, 2)}.items():
                mine = level == n
                for p in pieces:
                    at = where[mine, p]
                    assert (at >= 0).all()
                    got = words[at // 4]
                    out[mine] += got.float() % 977 / 977 + n / 10
            return out

        def add_head(weights, src, h, tok, w, counts, sizes):
            x = src[:, h]
            x.copy_(torch.tanh(x * weights.repeat(2)) + tok)
            parts = [part.float().square().view(len(part), 2, 256).sum((0, 1)) for part in x.split(sizes)]
            return torch.stack([p * (1 + 50 * (p > p.mean())) for p in parts])

        M.k = N(mix=mix, mm8=mm8, quant_blocks=lambda x: (x, None), route_all=lambda src, *a: (src.mean((0, 2)), src.mean((0, 2)), src.mean((0, 2))))
        M.attention, M.feed_forward, M.experts = attention, feed_forward, N(decode_planes=decode_planes, add_head=add_head)
        layers = {i: N(i=i, moe=i >= 2, mixers=[(1.1, 0), (.9, 0)], router=None, bias=None, lora={}, merge=lambda: (.3,)) for i in range(LAYERS)}
        embed = {n: (rand(4 * D, w), rand(4 * D) * .1) for n, w in (("video", 48), ("audio", 64), ("text", 5120))}
        final = [rand(n, 4 * D) / 99 for n in (48, 64)]

        step_counts = []
        oom_steps = set()
        step_counter = [0]
        directions = None
        orig_model_step = M.Model.step

        def tracked_step(self, clips, states, *a, **kw):
            step_counter[0] += 1
            if step_counter[0] in oom_steps:
                oom_steps.remove(step_counter[0])
                raise torch.cuda.OutOfMemoryError("simulated OOM")
            step_counts.append(len(clips))
            if directions is None:
                return orig_model_step(self, clips, states, *a, **kw)
            own = [c.sparse for c in clips]                          # what Mamad-Attn 0.6 keeps for a clip from step to step: here a number that only this clip has
            for c, sp in zip(clips, own):
                mine = c.text.float().sum().expand(64, 128, 16).clone()
                if sp.kept:
                    directions.append(torch.equal(sp.kept[7].uq, mine) and torch.equal(sp.kept[7].uk, mine[:8]))
                sp.kept[7], c.sparse = N(uq=mine, uk=mine[:8].clone(), sorted_at=1.), None
            try:
                return orig_model_step(self, clips, states, *a, **kw)
            finally:
                for c, sp in zip(clips, own):
                    c.sparse = sp

        M.Model.step = tracked_step

        def FakeModel(file, device, check, trunk, loras=None):
            model = object.__new__(M.Model)
            model.device, model.text, model.energy, model.embed, model.final, model.layers, model.shuttle, model.parts = device, {}, {}, dict(embed), final, layers, None, None
            for i in loras or ():
                layers[i].lora = loras[i]
            return model

        def fresh_init(self, file, device, check, trunk, loras=None):
            self.__dict__.update({k: v for k, v in FakeModel(None, cpu, None, None).__dict__.items() if k not in ("parts", "look", "sets")})

        def again(self, file, check, loras=None, top_k=8):
            self.embed["text"] = embed["text"]
            for i, layer in self.layers.items():
                layer.lora = (loras or {}).get(i) or {}
            return self

        M.Model.__init__, M.Model.again = fresh_init, again
        session.Model = T.Model = FakeModel
        cpu, FPS = torch.device("cpu"), 12.5
        comfy = sys.modules.setdefault("comfy", types.ModuleType("comfy"))
        comfy.model_management = sys.modules["comfy.model_management"] = N(get_torch_device=lambda: cpu)
        session.log.setLevel("ERROR")

        texts = [rand(n, 5120) / 50 for n in (5, 9, 5, 7)]
        B = lambda b, n: [1.] + [b] * (n - 1)

        def clean_threads():
            gc.collect()
            assert not [t.name for t in threading.enumerate() if "MAGI-2" in t.name], "threads left"
            assert not active_runs(), f"leaked runs: {active_runs()}"

        # -- BIT-EXACT NO-STOP PROOF for Session.run (multi-prompt + refs + Small Steps) and Run Together
        refs = R.Latents(images=[torch.ones(48, 1, 2, 2)], videos=[], audios=[torch.ones(4, 64)], audio_parents=[-1])
        frames = {0: torch.ones(48, 1, 3, 4), -1: -torch.ones(48, 1, 3, 4)}
        sound = torch.full((3, 64), 2.)
        W, H, SEC, N_STEPS, K_SMALL = 96, 64, 1.0, 4, 2
        t_len, a_len = lengths(SEC, FPS)
        levels_small = steps.schedule(N_STEPS)
        bigger = lambda clean, h, w: torch.nn.functional.interpolate(clean, size=(h, w), mode="nearest") * .9

        def make_small_batch(seeds_list):
            noises = torch.stack([seeded((48, t_len, H // 16, W // 16), sd, "base_video", cpu) for sd in seeds_list])
            sounds = [seeded((a_len, 64), sd, "base_audio", cpu) for sd in seeds_list]
            return SmallMod.for_clips([SmallMod.Choice(K_SMALL, .66, None, bigger)], noises, None, levels_small, sounds, {}, (7., 3.), cpu)

        spy_counts = {"drop": 0, "drop_jobs": 0}
        orig_drop2, orig_dj = C.drop, C.drop_jobs

        def wrap_d(*a, **k):
            spy_counts["drop"] += 1
            return orig_drop2(*a, **k)

        def wrap_dj(*a, **k):
            spy_counts["drop_jobs"] += 1
            return orig_dj(*a, **k)

        C.drop, C.drop_jobs = wrap_d, wrap_dj
        try:
            # 1) Session without Player / without ClipCancel
            torch.manual_seed(777)
            s_a = session.Session()
            step_counts.clear()
            with torch.inference_mode():
                out_a = s_a.run(
                    [texts[0], texts[1], texts[2]], root, "trunk", W, H, SEC, [10, 20, 30],
                    ram_gb=None, levels=levels_small, fps=FPS, refs=refs, bits=B(1.8, N_STEPS), device=cpu,
                    small=make_small_batch([10, 20, 30]),
                )
            rng_a, steps_a, rep_a = torch.get_rng_state(), list(step_counts), dict(s_a.report)
            s_a.close()
            clean_threads()

            # 2) Session WITH Player + active ClipCancel attached, nobody presses the cross
            torch.manual_seed(777)
            s_b = session.Session()
            step_counts.clear()
            with Player("node_eq", many=1) as player, torch.inference_mode():
                out_b = s_b.run(
                    [texts[0], texts[1], texts[2]], root, "trunk", W, H, SEC, [10, 20, 30],
                    ram_gb=None, levels=levels_small, fps=FPS, refs=refs, bits=B(1.8, N_STEPS), device=cpu,
                    small=make_small_batch([10, 20, 30]),
                )
                assert player.cancel.total == 3 and not player.cancel.stopped
            rng_b, steps_b, rep_b = torch.get_rng_state(), list(step_counts), dict(s_b.report)
            s_b.close()
            clean_threads()

            assert spy_counts["drop"] == 0, spy_counts
            assert steps_a == steps_b == [3, 3, 3, 3]
            assert torch.equal(rng_a, rng_b)
            assert len(out_a) == len(out_b) == 3
            for (va, aa), (vb, ab) in zip(out_a, out_b):
                assert torch.equal(va, vb) and torch.equal(aa, ab)
            for key in ("clips", "seed", "bits", "read_gb", "notes"):
                assert rep_a[key] == rep_b[key], (key, rep_a[key], rep_b[key])
            print("torch: bit-exact no-stop equivalence for Session + Small Steps OK (0 cancel calls)")

            # 3) Run Together (exact=True AND exact=False, including stochastic RNG sampler) with Player vs without
            class HomeEq:
                session = None

                def _begin(self, **settings):
                    return self.session, dict(dict(experts=root, trunk="trunk", ram_gb=None, fps=FPS, device=cpu, options={}), **settings)

            def euler_eq(home, text_i, bits, seed=7, width=64, height=48, seconds=.5, number=3, **more):
                work, settings = home._begin(width=width, height=height, seconds=seconds, levels=steps.schedule(number), bits=bits, **more)
                return work.run(texts[text_i], seed=seed, **settings)

            def noisy_eq(home, text_i, bits, seed=5, width=64, height=48, seconds=.5, number=3):
                work, settings = home._begin(width=width, height=height, seconds=seconds, levels=steps.schedule(2 * number), bits=bits)
                probe = FakeModel(None, cpu, None, None)
                probe.project(*texts)

                def drive(call):
                    clip = M.Clip(probe, texts[0], width, height, seconds, seed, FPS, None)
                    x, y = clip.video.clone(), clip.audio.clone()
                    torch.manual_seed(seed)
                    for i in range(number):
                        t = 1 - i / number
                        d, e = call(0, x, y, t, t)
                        d2, e2 = call(0, x - .1 * d, y - .1 * e, t * .9, t * .9)
                        x, y = x - .05 * (d + d2), y - .05 * (e + e2)
                        x = x + .01 * torch.randn_like(x)
                    return x, y
                return work.run([texts[text_i]], seed=seed, drive=drive, **settings)

            eq_about = dict(seconds="5 s", steps="3 steps", sampler="euler simple")
            eq_jobs = [
                (1, lambda h: euler_eq(h, 0, B(1.8, 3)), eq_about),
                (2, lambda h: euler_eq(h, 1, B(2.1, 4), seed=9, number=4), eq_about),
                (3, lambda h: noisy_eq(h, 3, B(1.7, 6), seed=5, number=3), eq_about),
            ]
            for exact_mode in (True, False):
                torch.manual_seed(888)
                h0 = HomeEq()
                with torch.inference_mode():
                    r0, _ = T.run(h0, eq_jobs, exact=exact_mode, at_once=0)
                rng0 = torch.get_rng_state()
                h0.session.close()
                clean_threads()

                torch.manual_seed(888)
                h1 = HomeEq()
                with Player("node_eq", many=3) as pl, torch.inference_mode():
                    r1, _ = T.run(h1, eq_jobs, exact=exact_mode, at_once=0, player=pl)
                    assert not pl.cancel.stopped
                rng1 = torch.get_rng_state()
                h1.session.close()
                clean_threads()

                assert spy_counts["drop_jobs"] == 0, spy_counts
                assert torch.equal(rng0, rng1)
                assert len(r0) == len(r1) == 3
                for (v0, a0), (v1, a1) in zip(r0, r1):
                    assert torch.equal(v0, v1) and torch.equal(a0, a1)
            print("torch: bit-exact no-stop equivalence for Run Together (exact=True/False + stochastic RNG) OK (0 cancel calls)")
        finally:
            C.drop, C.drop_jobs = orig_drop2, orig_dj

        # -- Session test 1: several prompts + references + given frames & sound
        s = session.Session()
        step_counts.clear()
        ctl = ClipCancel(3)
        seen_steps = [0]

        def prog_cancel(done, total, clean):
            if clean is not None:
                seen_steps[0] += 1
                if seen_steps[0] == 1:
                    assert cancel_clip(ctl.run_id, 1)[0] == 200

        with torch.inference_mode():
            out = s.run(
                [texts[0], texts[1], texts[2]], root, "trunk", 64, 48, 0.5, [11, 22, 33],
                ram_gb=None, levels=steps.schedule(4), fps=FPS, frames=frames, sound=sound, refs=refs,
                bits=B(1.8, 4), device=cpu, progress=prog_cancel, cancel=ctl,
            )
        assert len(out) == 2 and step_counts == [3, 2, 2, 2], (len(out), step_counts)
        for v, a in out:
            assert torch.equal(v[:, 0:1], frames[0]) and torch.equal(v[:, -1:], frames[-1]) and torch.equal(a[:3], sound)
        assert s.report["clips"] == 2 and s.report["seed"] == [11, 33]
        rep_txt = Rep.text(s.report)
        assert "Clip 2 stopped after step 1. The others go on." in rep_txt, rep_txt
        assert "Clip 1: seed 11" in rep_txt and "Clip 3: seed 33" in rep_txt and "<function" not in rep_txt, rep_txt
        assert ctl.cancel(0)[0] == 404  # closed/finished after run
        s.close()
        clean_threads()
        print("torch: Session several prompts + references + frames/sound cancel OK")

        # -- Session test 2: Small Steps (mid-small, boundary, sequential multi-drop, cancel-all)
        for cancel_at_step in (1, 2):
            s = session.Session()
            step_counts.clear()
            sm = make_small_batch([10, 20, 30])
            ctl_sm, seen_sm = ClipCancel(3), [0]

            def prog_sm(done, total, clean, target=cancel_at_step, c_sm=ctl_sm, st=seen_sm):
                if clean is not None:
                    st[0] += 1
                    if st[0] == target:
                        assert cancel_clip(c_sm.run_id, 1)[0] == 200

            with torch.inference_mode():
                out_sm = s.run(
                    [texts[0], texts[1], texts[2]], root, "trunk", W, H, SEC, [10, 20, 30],
                    ram_gb=None, levels=levels_small, fps=FPS, bits=B(1.8, N_STEPS), device=cpu,
                    small=sm, progress=prog_sm, cancel=ctl_sm,
                )
            assert len(out_sm) == 2
            expected_counts = [3, 2, 2, 2] if cancel_at_step == 1 else [3, 3, 2, 2]
            assert step_counts == expected_counts, (cancel_at_step, step_counts)
            assert all(v.shape == (48, t_len, H // 16, W // 16) and torch.isfinite(v).all() for v, _ in out_sm)
            assert s.report["seed"] == [10, 30]
            s.close()
            clean_threads()

        # sequential drops across small steps (drop clip 1 at step 1, drop clip 2 at step 2 -> clip 0 survives)
        s = session.Session()
        step_counts.clear()
        ctl_seq, seen_seq = ClipCancel(3), [0]

        def prog_seq(done, total, clean):
            if clean is not None:
                seen_seq[0] += 1
                if seen_seq[0] == 1:
                    assert cancel_clip(ctl_seq.run_id, 1)[0] == 200
                elif seen_seq[0] == 2:
                    assert cancel_clip(ctl_seq.run_id, 2)[0] == 200

        with torch.inference_mode():
            out_seq = s.run(
                [texts[0], texts[1], texts[2]], root, "trunk", W, H, SEC, [10, 20, 30],
                ram_gb=None, levels=levels_small, fps=FPS, bits=B(1.8, N_STEPS), device=cpu,
                small=make_small_batch([10, 20, 30]), progress=prog_seq, cancel=ctl_seq,
            )
        assert len(out_seq) == 1 and step_counts == [3, 2, 1, 1] and s.report["seed"] == [10]
        s.close()
        clean_threads()

        # cancel all during Small Steps -> skips enlarge & raises InterruptProcessingException
        enlarged = [0]

        def count_bigger(clean, h, w):
            enlarged[0] += 1
            return bigger(clean, h, w)

        s = session.Session()
        step_counts.clear()
        noises = torch.stack([seeded((48, t_len, H // 16, W // 16), sd, "base_video", cpu) for sd in (10, 20)])
        sounds = [seeded((a_len, 64), sd, "base_audio", cpu) for sd in (10, 20)]
        sm_all = SmallMod.for_clips([SmallMod.Choice(K_SMALL, .66, None, count_bigger)], noises, None, levels_small, sounds, {}, (7., 3.), cpu)
        ctl_sall, seen_sall = ClipCancel(2), [0]

        def prog_sall(done, total, clean):
            if clean is not None:
                seen_sall[0] += 1
                if seen_sall[0] == 1:
                    assert cancel_clip(ctl_sall.run_id, 0)[0] == 200
                    assert cancel_clip(ctl_sall.run_id, 1)[0] == 200

        raised_sm = None
        try:
            with torch.inference_mode():
                s.run([texts[0], texts[1]], root, "trunk", W, H, SEC, [10, 20],
                      ram_gb=None, levels=levels_small, fps=FPS, bits=B(1.8, N_STEPS), device=cpu,
                      small=sm_all, progress=prog_sall, cancel=ctl_sall)
        except Exception as e:
            raised_sm = e
        assert raised_sm is not None and type(raised_sm).__name__ == "InterruptProcessingException"
        assert enlarged[0] == 0 and step_counts == [2]
        s.close()
        clean_threads()
        print("torch: Session Small Steps (mid-small, boundary, sequential, cancel-all) OK")

        # -- Session test 3: Piece-processed clips (Parts.cut re-cuts cleanly when clip count drops 3 -> 2)
        parts_obj = PartsMod.Parts(128, waiting=256, device="cpu", memory=lambda sz: N(data=torch.zeros(sz, dtype=torch.uint8), size=sz, close=lambda: None))
        dummy_clips = [N(sizes=[160, 64, 32], T=256), N(sizes=[160, 64, 32], T=256), N(sizes=[160, 64, 32], T=256)]
        cut3 = parts_obj.cut(dummy_clips)
        assert len(cut3) == 3 and len(parts_obj.rooms) > 0
        rooms_before = len(parts_obj.rooms)
        cut2 = parts_obj.cut([dummy_clips[0], dummy_clips[2]])
        assert len(cut2) == 2 and len(parts_obj.rooms) == rooms_before  # locked rooms reused, no leak
        assert [p.j for some in cut2 for p in some] == [0, 0, 1, 1]
        parts_obj.close()
        assert parts_obj.ram_bytes == 0
        print("torch: Parts.cut re-cuts cleanly on 3 -> 2 clip drop without leaking locked RAM OK")

        # -- Session test 4: Multi-group batch (4 clips, together=2) + 404 on finished clip + OOM retry after cancel
        old_share_out = session.share_out
        session.share_out = lambda *a, **k: 2
        try:
            s = session.Session()
            step_counts.clear()
            ctl_mg = ClipCancel(4)
            step_seen = [0]
            finished_404 = []

            def prog_mg(done, total, clean):
                if clean is not None:
                    step_seen[0] += 1
                    if step_seen[0] == 1:
                        assert cancel_clip(ctl_mg.run_id, 1)[0] == 200  # cancel clip 1 in group 1
                    elif step_seen[0] == 4:
                        # Group 1 is done (clip 0 finished); cancelling clip 0 during Group 2 must return 404
                        finished_404.append(cancel_clip(ctl_mg.run_id, 0)[0])

            with torch.inference_mode():
                out_mg = s.run(
                    [texts[0], texts[1], texts[2], texts[3]], root, "trunk", 64, 48, 0.5, [1, 2, 3, 4],
                    ram_gb=None, levels=steps.schedule(3), fps=FPS, bits=B(1.8, 3), device=cpu,
                    progress=prog_mg, cancel=ctl_mg,
                )
            assert len(out_mg) == 3, len(out_mg)  # clip 0, clip 2, clip 3 (cancelled clip 1 NOT re-run!)
            assert step_counts == [2, 1, 1, 2, 2, 2], step_counts
            assert finished_404 == [404], finished_404
            assert [r["seed"] for r in s.reports] == [[1], [3, 4]]
            s.close()
            clean_threads()
        finally:
            session.share_out = old_share_out

        # OOM retry after clip 1 cancelled in step 1 -> step 2 retries with only surviving [0, 2]
        s = session.Session()
        step_counts.clear()
        step_counter[0] = 0
        oom_steps.clear()
        oom_steps.add(2)  # OOM on step 2 (after clip 1 dropped after step 1)
        ctl_oom, seen_oom = ClipCancel(3), [0]
        old_give, directions = session.give, []

        def give_kept(clip, *more):
            clip.sparse = N(kept={}, notes=[])
            return clip
        session.give = give_kept

        def prog_oom(done, total, clean):
            if clean is not None:
                seen_oom[0] += 1
                if seen_oom[0] == 1:
                    assert cancel_clip(ctl_oom.run_id, 1)[0] == 200

        with torch.inference_mode():
            out_oom = s.run(
                [texts[0], texts[1], texts[2]], root, "trunk", 64, 48, 0.5, [1, 2, 3],
                ram_gb=None, levels=steps.schedule(3), fps=FPS, bits=B(1.8, 3), device=cpu,
                progress=prog_oom, cancel=ctl_oom,
            )
        assert len(out_oom) == 2 and step_counts == [3, 2, 2] and s.report["seed"] == [1, 3], (len(out_oom), step_counts)
        assert directions == [True] * 4, directions                  # clips 0 and 2 in steps 2 and 3, step 2 with clips built anew
        session.give, directions = old_give, None
        s.close()
        clean_threads()
        print("torch: Session multi-group batch, 404 on finished clip, and OOM retry after cancel OK")

        # -- Run Together tests
        class Home:
            session = None

            def _begin(self, **settings):
                return self.session, dict(dict(experts=root, trunk="trunk", ram_gb=None, fps=FPS, device=cpu, options={}), **settings)

        def euler(home, text_i, bits, seed=7, width=64, height=48, seconds=.5, number=3, **more):
            work, settings = home._begin(width=width, height=height, seconds=seconds, levels=steps.schedule(number), bits=bits, **more)
            return work.run(texts[text_i], seed=seed, **settings)

        def second_order(home, text_i, bits, seed=5, width=64, height=48, seconds=.5, number=3, random=True):
            work, settings = home._begin(width=width, height=height, seconds=seconds, levels=steps.schedule(2 * number), bits=bits)
            probe = FakeModel(None, cpu, None, None)
            probe.project(*texts)

            def drive(call):
                clip = M.Clip(probe, texts[0], width, height, seconds, seed, FPS, None)
                x, y = clip.video.clone(), clip.audio.clone()
                if random:
                    torch.manual_seed(seed)
                for i in range(number):
                    t = 1 - i / number
                    d, e = call(0, x, y, t, t)
                    d2, e2 = call(0, x - .1 * d, y - .1 * e, t * .9, t * .9)
                    x, y = x - .05 * (d + d2), y - .05 * (e + e2)
                    if random:
                        x = x + .01 * torch.randn_like(x)
                return x, y
            return work.run([texts[text_i]], seed=seed, drive=drive, **settings)

        jobs_map = dict(
            moose=lambda h: euler(h, 0, B(1.8, 3)),
            station=lambda h: euler(h, 1, B(2.1, 5), seed=9, width=96, height=64, seconds=1., number=5),
            chess=lambda h: euler(h, 2, B(1.6, 4), seed=3, number=4),
            noisy=lambda h: second_order(h, 3, B(1.7, 6), seed=5, number=3, random=True),
        )
        about = dict(seconds="5 s", steps="3 steps", sampler="euler simple")

        def run_alone(name):
            h = Home()
            h.session = session.Session()
            res = jobs_map[name](h)
            h.session.close()
            clean_threads()
            return res

        truth = {n: run_alone(n) for n in jobs_map}
        eq = lambda results, names: len(results) == len(names) and all(torch.equal(a, b) for r, n in zip(results, names) for a, b in zip(r, truth[n]))

        # Together test A: cancel middle job (station) after round 1 -> exact=True surviving [moose, chess] bit-for-bit as alone & input order preserved
        home = Home()
        ctl_t = ClipCancel(3)
        prog_rounds = [0]

        def prog_t(done_l, total_l):
            if done_l == LAYERS * 3 and prog_rounds[0] == 0:
                prog_rounds[0] += 1
                assert handle_cancel_request({"run_id": ctl_t.run_id, "clip_index": 1})[0] == 200

        with torch.inference_mode():
            res_t, rep_t = T.run(home, [(i + 1, jobs_map[n], about) for i, n in enumerate(["moose", "station", "chess"])],
                                 exact=True, at_once=0, progress=prog_t, cancel=ctl_t)
        assert eq(res_t, ["moose", "chess"]), "surviving Run Together clips differ or wrong order"
        assert "STOPPED after step 1." in rep_t, rep_t
        clean_threads()

        # Together test B: shared bits (exact=False) cancel clip 0 -> surviving [1, 2] complete cleanly
        ctl_sh, sh_sent = ClipCancel(3), [False]

        def prog_sh(done_l, total_l):
            if done_l >= LAYERS and not sh_sent[0]:
                sh_sent[0] = True
                assert cancel_clip(ctl_sh.run_id, 0)[0] == 200

        with torch.inference_mode():
            res_sh, rep_sh = T.run(home, [(i + 1, jobs_map[n], about) for i, n in enumerate(["moose", "station", "chess"])],
                                   exact=False, at_once=0, progress=prog_sh, cancel=ctl_sh)
        assert len(res_sh) == 2 and "STOPPED after step 1." in rep_sh
        clean_threads()

        # Together test C: queued job cancelled before its first step (at_once=1)
        ctl_q = ClipCancel(3)
        ctl_q.cancel(2)  # cancel chess before it ever starts
        with torch.inference_mode():
            res_q, rep_q = T.run(home, [(i + 1, jobs_map[n], about) for i, n in enumerate(["moose", "station", "chess"])],
                                 exact=True, at_once=1, cancel=ctl_q)
        assert eq(res_q, ["moose", "station"]) and "STOPPED after step 0." in rep_q
        clean_threads()

        # Together test D: stochastic RNG sampler (noisy) preserved bit-for-bit when sibling (moose) is cancelled
        ctl_rng, rng_sent = ClipCancel(2), [False]

        def prog_rng(done_l, total_l):
            if done_l >= LAYERS and not rng_sent[0]:
                rng_sent[0] = True
                assert cancel_clip(ctl_rng.run_id, 0)[0] == 200

        with torch.inference_mode():
            res_rng, rep_rng = T.run(home, [(1, jobs_map["moose"], about), (2, jobs_map["noisy"], about)],
                                     exact=True, at_once=2, progress=prog_rng, cancel=ctl_rng)
        assert eq(res_rng, ["noisy"]) and "STOPPED after step 1." in rep_rng
        clean_threads()

        # Together test E: cancelling an already-finished job returns 404 safely without crashing surviving job
        ctl_fin = ClipCancel(2)
        fin_codes = []

        def prog_fin(done_l, total_l):
            # after round 3 (moose finishes in 3 steps, station needs 5), cancel moose (index 0)
            if done_l >= LAYERS * 6 + LAYERS and not fin_codes:
                fin_codes.append(cancel_clip(ctl_fin.run_id, 0)[0])

        with torch.inference_mode():
            res_fin, rep_fin = T.run(home, [(1, jobs_map["moose"], about), (2, jobs_map["station"], about)],
                                     exact=True, at_once=2, progress=prog_fin, cancel=ctl_fin)
        assert eq(res_fin, ["moose", "station"]) and fin_codes == [404], fin_codes
        clean_threads()

        # Together test F: cancelling ALL jobs raises InterruptProcessingException cleanly
        ctl_tall, tall_sent = ClipCancel(2), [False]

        def prog_tall(done_l, total_l):
            if done_l >= LAYERS and not tall_sent[0]:
                tall_sent[0] = True
                assert cancel_clip(ctl_tall.run_id, 0)[0] == 200
                assert cancel_clip(ctl_tall.run_id, 1)[0] == 200

        raised_t = None
        try:
            with torch.inference_mode():
                T.run(home, [(1, jobs_map["moose"], about), (2, jobs_map["chess"], about)],
                      exact=True, at_once=2, progress=prog_tall, cancel=ctl_tall)
        except Exception as e:
            raised_t = e
        assert raised_t is not None and type(raised_t).__name__ == "InterruptProcessingException", raised_t
        clean_threads()

        home.session.close()
        clean_threads()
        print("torch: Run Together (exact, shared bits, queued, stochastic RNG, 404 on finished, cancel-all) OK")


def main():
    test_clip_cancel_lifecycle()
    test_zero_work_when_unused()
    test_http_contract_and_routes()
    test_thread_safety()
    test_player_preview_events_and_no_stop_byte_exact()
    test_stop_clip_js_contract()
    if not HAS_TORCH:
        print("PyTorch not installed in this environment: skipped Part 2 (run on a PyTorch host for full suite).")
        return
    run_torch_tests(sys.argv[1] if len(sys.argv) > 1 else None)
    print("ALL cancel-clip tests passed.")


if __name__ == "__main__":
    main()
