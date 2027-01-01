"""Offer idle card memory to ComfyUI before it unloads a model.
ComfyUI's buttons 'Unload Models' and 'Free model and node cache' also give back the RAM that our nodes keep for the next clip. ComfyUI does not count that RAM as a model, and tells
no node that a button was pressed: both buttons only leave a mark in its queue. The queue reads it when nothing runs, and that is when the RAM goes."""
import contextlib
import functools
import gc
import logging
import sys
import threading
import traceback

log = logging.getLogger("MAGI-2 Home")


_local = threading.local()


def _holder():
    module = sys.modules.get(__package__ + ".session")
    return module and module._holder()


def can_keep_card():
    """Standalone runs need no hook. In ComfyUI keep only if we can give it back."""
    mm = sys.modules.get("comfy.model_management")
    if mm is None:
        return __package__ == "engine"
    return getattr(getattr(mm, "free_memory", None), "magi2", None) is watch_memory


@contextlib.contextmanager
def our_unload():
    """Our own preflight moves other models off the card. Other threads may still need room."""
    before = getattr(_local, "ours", False)
    _local.ours = True
    try:
        yield
    finally:
        _local.ours = before


def make_room(mm, required, device):
    session = _holder()
    if session is None or device is None or required is None or required <= 0:
        return
    if getattr(device, "type", None) in ("cpu", "mps"):
        return
    # unload_all_models asks for 1e30 bytes. Even a failed memory probe must not block it.
    need = required if required >= 1e30 else required - mm.get_free_memory(device)
    if need > 0 and session.yield_card(device, need):
        mm.soft_empty_cache()


def let_go(device):
    """Everything that the last clip left on this card goes. Returns its bytes: 0 while a clip runs, or if there is nothing."""
    session = _holder()
    return 0 if session is None or getattr(device, "type", device) in ("cpu", "mps") else session.yield_card(device, 1e30)


def with_room(device, work):
    """work(). If the card runs full while something of the last clip is still there, that goes, and the work is done once more."""
    import torch
    try:
        return work()
    except torch.cuda.OutOfMemoryError as e:
        if not let_go(device):
            raise
        traceback.clear_frames(e.__traceback__)                      # they hold what the work had on the card
    gc.collect()
    torch.cuda.empty_cache()
    return work()


def watch_memory(mm):
    """Offer idle expert storage before ComfyUI starts moving models off the card."""
    free = mm.free_memory
    if getattr(free, "magi2", None) is watch_memory:
        return
    if not all(callable(f) for f in (free, mm.get_free_memory, mm.soft_empty_cache)):
        raise TypeError("ComfyUI memory management is unavailable")

    @functools.wraps(free)
    def free_memory(*args, **kwargs):
        if not getattr(_local, "ours", False):
            try:
                make_room(mm, args[0] if args else kwargs.get("memory_required"), args[1] if len(args) > 1 else kwargs.get("device"))
            except Exception as e:
                log.warning("The card memory could not be given back: %r", e)
        return free(*args, **kwargs)
    free_memory.magi2 = watch_memory
    mm.free_memory = free_memory


def give_back(session=None):
    """GB that went back to the system. session: None is the one that holds RAM now."""
    session = session or _holder()
    if session is None or (session.loader is None and session.trunk is None and getattr(session, "thread", None) is None and getattr(session, "rests", None) is None):
        return 0.
    gb = ((session.loader.host_bytes if session.loader else 0) + (session.trunk.size if session.trunk else 0)) / 1e9
    session.close()
    if gb:
        log.info("%.0f GB of RAM given back. The next clip reserves it again.", gb)
    return gb


def watch(queue):
    """queue: ComfyUI's class PromptQueue."""
    read = queue.get_flags
    if hasattr(read, "magi2"):
        return

    @functools.wraps(read)
    def get_flags(self, *args, **kwargs):
        flags = read(self, *args, **kwargs)
        try:
            clips = sys.modules.get(__package__ + ".last_clips")
            if clips and flags.get("free_memory"):                   # the button 'Free model and node cache'
                clips.clear()
            if not self.currently_running and (flags.get("unload_models") or flags.get("free_memory") or not getattr(_holder(), "keep_ram", True)):       # the last: stopped while the text was encoded
                give_back()
        except Exception as e:                                       # the queue must go on
            log.warning("The RAM could not be given back: %r", e)
        return flags
    get_flags.magi2 = True
    queue.get_flags = get_flags


MODELS, MARGIN = (".safetensors", ".sft", ".gguf", ".ckpt", ".pt", ".pth", ".bin"), 4.       # the endings of model files; GB for the rest of another workflow
_before = set()                                                      # the model files of the Run before: ComfyUI still has them in RAM


def files_of(graph):
    """{path: bytes} of the model files that a workflow names."""
    import os
    import folder_paths
    found = {}
    for node in graph.values():
        for value in (node.get("inputs") or {}).values():
            if isinstance(value, str) and value.lower().endswith(MODELS):
                path = next((p for kind in list(folder_paths.folder_names_and_paths) if (p := folder_paths.get_full_path(kind, value))), None)
                if path:
                    found[path] = os.path.getsize(path)
    return found


alone = True                                                         # whether this Run has only our nodes and ComfyUI's own. The trunk stays on the card only then


def _others(graph):
    """Whether a workflow has nodes of other extensions. Many of them take the card without asking ComfyUI, and would find it full."""
    import nodes
    known = getattr(nodes, "NODE_CLASS_MAPPINGS", {})
    where = lambda name: str(getattr(known.get(name), "RELATIVE_PYTHON_MODULE", "nodes"))
    return any(x.startswith("custom_nodes.") and x != where("MAGI2HomeLoadModel") for x in (where(node.get("class_type")) for node in graph.values()))


def for_others(graph):
    """Before a Run. graph: its nodes. A workflow without our model gets our RAM if its own models don't fit beside it. Returns the GB."""
    global alone
    ours, session = any(node.get("class_type") == "MAGI2HomeLoadModel" for node in graph.values()), _holder()
    alone = ours and not _others(graph)
    if not alone and hasattr(session, "leave_card"):
        session.leave_card()
    if ours:
        _before.clear()                                              # ComfyUI drops what this workflow doesn't use
        return 0.
    files = files_of(graph)
    new = sum(size for path, size in files.items() if path not in _before) / 1e9
    _before.clear()
    _before.update(files)
    if not new or _holder() is None:
        return 0.
    from .settings import free_ram_gb
    free = free_ram_gb()
    if free >= new + MARGIN:
        return 0.
    gb = give_back()
    if gb:
        log.info("The other workflow loads %.0f GB of models, and only %.0f GB of RAM were free.", new, free)
    return gb


def watch_runs(queue):
    """queue: ComfyUI's class PromptQueue."""
    take = queue.get
    if hasattr(take, "magi2_ram"):
        return

    @functools.wraps(take)
    def get(self, *args, **kwargs):
        got = take(self, *args, **kwargs)
        try:
            if got:
                for_others(got[0][2])
        except Exception as e:                                       # the Run must go on
            log.warning("The RAM could not be given to the other workflow: %r", e)
        return got
    get.magi2_ram = True
    queue.get = get
