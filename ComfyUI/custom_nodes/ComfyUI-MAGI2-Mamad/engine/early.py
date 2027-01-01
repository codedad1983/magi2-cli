"""'Take it now': the clip ends after the running step, and what comes out is the model's own idea of the finished clip at that step, picture and sound.

The steps that are done stay on the disk as after a stop (resume.py), so the clip can still be made in full. A run that nobody ends early never comes past `wanted`.
What is saved behind such a sampler gets ENDED in its name. web/take_now.js shows the button."""
import contextlib
import logging
import re
import threading
import uuid
from collections import OrderedDict

from . import shown

log = logging.getLogger("MAGI-2 Home")
EVENT, ROUTE = "magi2_home_take_now", "/magi2_home/take_now"
ENDED = "_ended_early_step_{}_of_{}"
MOST = 200                                                           # samplers that are remembered as ended early
_runs, _local, _ended = {}, threading.local(), OrderedDict()         # {run_id: its Offer}; the Offer of this thread; {what a sampler was asked: (step, steps)}


class Taken(Exception):
    """Leaves ComfyUI's sampler when that one leads. clean: its idea of the clip, as its callback got it. small: during the small steps."""
    def __init__(self, step, clean, small=False):
        super().__init__(f"Ended early after step {step}.")
        self.step, self.clean, self.small = step, clean, small


class Offer:
    """One run that can be ended early. wanted: the button was pressed. taken: the step after which it ended."""
    def __init__(self, node_id, steps, prompt_id=None):
        self.run_id, self.node_id, self.prompt_id, self.steps = uuid.uuid4().hex, node_id, prompt_id, steps
        self.wanted, self.taken, self.step, self.kept, self.sounds = False, None, 0, False, []

    def heard(self, step, clean):
        """After every step: [(video, sound)], one per clip."""
        self.step, self.sounds = step, [sound for _, sound in clean]
        self.tell()

    def line(self):
        return f"Ended early, after step {self.taken} of {self.steps}." + (" 'Make the full clip' in the sampler goes on from the finished steps." if self.kept else "")

    def tell(self, over=False):
        state = "taken" if over and self.taken is not None else "over" if over else "taking" if self.wanted else "running"
        try:
            from server import PromptServer
            server = PromptServer.instance
            if server.client_id and self.node_id is not None:        # never to the pages of others
                server.send_sync(EVENT, dict(run_id=self.run_id, node_id=str(self.node_id), prompt_id=self.prompt_id, step=self.step if self.taken is None else self.taken, steps=self.steps, state=state, kept=self.kept), server.client_id)
        except Exception as e:                                       # outside ComfyUI, or the page is gone
            log.debug("'Take it now' is not shown: %r", e)


def active():
    return getattr(_local, "offer", None)


@contextlib.contextmanager
def offer(steps, allowed=True):
    """Around session.run() in a node. Gives the Offer, or None if this run cannot be ended early."""
    if not allowed or steps < 2:
        yield None
        return
    node_id = prompt_id = None
    try:
        from comfy_execution.utils import get_executing_context
        now = get_executing_context()
        node_id, prompt_id = now.node_id, now.prompt_id
    except Exception:                                                # an older ComfyUI: no button
        pass
    one, before = Offer(node_id, steps, prompt_id), active()
    _runs[one.run_id] = _local.offer = one
    one.tell()
    try:
        yield one
        remember(node_id, prompt_id, one.taken, steps)
    finally:
        _local.offer = before
        _runs.pop(one.run_id, None)
        one.tell(over=True)


def take(run_id):
    """What the button does -> (status of the answer, the answer). Without a run_id, for scripts: the clip that is being made."""
    one = _runs.get(run_id) if isinstance(run_id, str) else next(iter(list(_runs.values())), None) if run_id is None else None
    if one is None:
        return 404, {"ok": False, "error": "This clip is finished."}
    one.wanted = True
    one.tell()
    return 200, {"ok": True}


# ---- the names of the files

def remember(node_id, prompt_id, step, steps):
    """step: None if this sampler made all of them."""
    if step is None and not _ended:
        return
    graph = shown.live(prompt_id)
    node = str(node_id).split(".")[0]
    if not graph or node not in graph:
        return
    key = shown.mark(graph, node)                                    # before the names change
    was = _ended.pop(key, None)
    if step is not None:
        _ended[key] = step, steps
    elif not was:
        return
    while len(_ended) > MOST:
        _ended.popitem(last=False)
    rename(graph, node, step, steps)


def rename(graph, node, step, steps):
    """The files that come from this sampler get the word, whatever node saves them. graph: the running prompt itself. step: None takes the word away again. ComfyUI's history and the page keep the names as typed."""
    for other, it in graph.items():
        inputs = it.get("inputs", {})
        if other != node and isinstance(inputs.get("filename_prefix"), str) and any(node in shown.before(graph, link) for link in inputs.values()):
            inputs["filename_prefix"] = re.sub(re.escape(ENDED).replace(r"\{\}", r"\d+") + "$", "", inputs["filename_prefix"]) + ("" if step is None else ENDED.format(step, steps))


def begin(graph):
    """A new Run: a sampler that ended early in an earlier one may give its clip again from ComfyUI's cache."""
    marks = {}
    for node, found in [(node, _ended[key]) for node in graph if (key := shown.mark(graph, node, marks)) in _ended] if _ended else ():
        rename(graph, node, *found)


def before(graph, link):
    """(step, steps) if what comes through this wire was ended early, else None."""
    marks = {}
    return next((_ended[key] for node in reversed(shown.before(graph or {}, link)) if (key := shown.mark(graph, node, marks)) in _ended), None) if _ended else None


def routes(server):
    from aiohttp import web

    @server.routes.post(ROUTE)
    async def _take(request):
        try:
            body = await request.json()
        except Exception:
            body = None
        status, answer = take(body.get("run_id") if isinstance(body, dict) else 0)
        return web.json_response(answer, status=status)


try:
    from server import PromptServer as _Server
    if getattr(_Server, "instance", None):
        routes(_Server.instance)
except ImportError:                                                  # outside ComfyUI
    pass
