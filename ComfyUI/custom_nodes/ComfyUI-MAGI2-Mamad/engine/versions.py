"""Says once, at the start, that this ComfyUI is older than the one the nodes are made for. Nothing is refused."""
import re

COMFYUI = "0.50"                                                     # as in README.md and pyproject.toml


def _numbers(version):
    return tuple(int(n) for n in re.findall(r"\d+", str(version))[:2])


def old(version):
    """The line for the console, or nothing. A version that can't be read says nothing."""
    now = _numbers(version)
    if len(now) == 2 and now < _numbers(COMFYUI):
        return f"{f'This is ComfyUI {version}' if any(now) else 'This ComfyUI is very old'}. These nodes are made for {COMFYUI} or newer: update ComfyUI if one is missing or fails."


def notice():
    try:
        from comfyui_version import __version__
    except ImportError:                                              # ComfyUI before 0.3
        __version__ = "0.0"
    return old(__version__)
