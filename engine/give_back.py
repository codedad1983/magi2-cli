"""Offer idle card memory to ComfyUI before it unloads a model.
ComfyUI's buttons 'Unload Models' and 'Free model and node cache' also give back the RAM that our nodes keep for the next clip. ComfyUI does not count that RAM as a model, and tells
no node that a button was pressed: both buttons only leave a mark in its queue. The queue reads it when nothing runs, and that is when the RAM goes."""
import contextlib
import functools
import logging
import sys
import threading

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
    if session is None or (session.loader is None and session.trunk is None and getattr(session, "thread", None) is None):
        return 0.
    gb = ((session.loader.host_bytes if session.loader else 0) + (session.trunk.size if session.trunk else 0)) / 1e9
    session.close()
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
            if not self.currently_running and (flags.get("unload_models") or flags.get("free_memory") or not getattr(_holder(), "keep_ram", True)):       # the last: stopped while the text was encoded
                give_back()
        except Exception as e:                                       # the queue must go on
            log.warning("The RAM could not be given back: %r", e)
        return flags
    get_flags.magi2 = True
    queue.get_flags = get_flags
