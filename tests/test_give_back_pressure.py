"""ComfyUI asks for card memory. python tests/test_give_back_pressure.py, no card or weights."""
import sys
import types
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

root = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, root)
from engine import give_back as standalone
assert standalone.can_keep_card()

sys.modules["home"] = types.ModuleType("home")
sys.modules["home"].__path__ = [root]
from home import nodes
from home.engine import give_back as back

card = torch.device("cuda:0")
events, result = [], object()


class Session:
    loader = types.SimpleNamespace(host_bytes=100)
    trunk = None
    idle = kept = True

    def yield_card(self, device, needed):
        assert needed > 0
        if not self.idle or not self.kept or device != card:
            return 0
        events.append(needed)
        self.kept = False
        return 50

    def close(self):
        self.loader, self.kept = None, False


def free(*args, **kwargs):
    events.append((args, kwargs))
    if kwargs.get("fail"):
        raise ValueError("from ComfyUI")
    return result


session = Session()
sys.modules["home.engine.session"] = types.SimpleNamespace(_holder=weakref.ref(session))
mm = types.SimpleNamespace(free_memory=free, get_free_memory=lambda device: available, get_torch_device=lambda: card,
                           soft_empty_cache=lambda: events.append("empty"), throw_exception_if_processing_interrupted=lambda: None,
                           unload_all_models=lambda: mm.free_memory(1e30, card))
sys.modules["comfy"] = types.SimpleNamespace(model_management=mm)
sys.modules["comfy.model_management"] = mm
assert not back.can_keep_card()
back.watch_memory(mm)
hook = mm.free_memory
back.watch_memory(mm)
assert back.can_keep_card() and hook is mm.free_memory and hook.__wrapped__ is free

available = 100
for args, kw in [((100, card), {}), ((101, torch.device("cpu")), {}), ((101, torch.device("cuda:1")), {}), ((0, card), {"ram_required": 999})]:
    events.clear()
    assert hook(*args, **kw) is result and events == [(args, kw)] and session.kept
for args, kw in [((105, card, [], False, 8), {}), ((), dict(memory_required=105, device=card, keep_loaded=[], for_dynamic=True, ram_required=9)),
                 ((105,), dict(device=card, future=True))]:
    events.clear()
    session.kept = True
    assert hook(*args, **kw) is result and events == [5, "empty", (args, kw)] and session.loader
try:
    hook(10, card, fail=True)
except ValueError as e:
    assert str(e) == "from ComfyUI"
else:
    raise AssertionError("Original exception lost")

session.kept = True
nodes._empty_card(direct=False)
assert session.kept
available = nodes.DIRECT_BYTES
nodes._empty_card()
assert session.kept
available -= 1
nodes._empty_card()
assert not session.kept and events[-2:] == [1, "empty"]
session.kept, session.idle = True, False
mm.unload_all_models()
assert session.kept
session.idle = True
with back.our_unload():
    nodes._empty_card(direct=False)
    mm.unload_all_models()
    assert session.kept
    with ThreadPoolExecutor(1) as worker:
        worker.submit(mm.unload_all_models).result()
assert not session.kept and events[-3] == 1e30 and session.loader
session.kept = True
mm.unload_all_models()
assert not session.kept and session.loader


class Queue:
    currently_running = {}

    def get_flags(self, flags):
        return flags


back.watch(Queue)
for button in ("unload_models", "free_memory"):
    session = Session()
    sys.modules["home.engine.session"]._holder = weakref.ref(session)
    flags = {button: True}
    assert Queue().get_flags(flags) is flags and session.loader is None and not session.kept
sampler = nodes.MAGI2HomeSampler()
sampler.session, sampler.keep_ram = Session(), False
sampler.rest()
assert sampler.keep_ram and sampler.session.loader is None and not sampler.session.kept
mm.free_memory = free
assert not back.can_keep_card()
print("Idle card pressure, direct work, external unload, buttons and keep_ram passed.")
