"""Says when a new version of these nodes is out, what it brings, and installs it with git. web/updates.js shows it.
A folder that ComfyUI Manager made is updated there: the page then says what to press, once the Comfy Registry has the version.
Only the page asks, so nothing happens while ComfyUI starts. GitHub, and the registry for such a folder, get one request an hour at most, and it says nothing about the PC."""
import asyncio
import ipaddress
import json
import logging
import os
import re
import shutil
import threading
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

from .download import _context
from .report import VERSION

try:
    from .. import installer
    Problem = installer.Problem
except ImportError:                                                  # the copy in the Comfy Registry comes without it: ComfyUI Manager installs and updates there
    installer = None

    class Problem(Exception):
        """Its text is for the user."""

log = logging.getLogger("MAGI-2 Home")
FOLDER = Path(__file__).absolute().parent.parent                     # absolute() keeps a link, resolve() would follow it
SOURCE = "https://raw.githubusercontent.com/mamad8c/ComfyUI-MAGI2-Mamad/main/docs/changelog.md"
REGISTRY = "https://api.comfy.org/nodes/comfyui-magi2-mamad"          # the name in pyproject.toml
SETTING = "MAGI2Home.NewVersions"                                    # as in web/updates.js
START = "install_windows.bat" if os.name == "nt" else "python3 installer.py"
MANAGER = "In the Manager, search for MAGI2-Mamad, press Update, then restart ComfyUI."
MANAGER_UNCHECKED = "In the Manager, search for MAGI2-Mamad, press the arrow beside Update, choose Latest Installable, then restart ComfyUI."
BY_HAND = f"Close ComfyUI, then start {START} in the folder of these nodes."
_text, _asked, _thread = "", None, None
_registry = {}                                                       # its newest version: {version, status}
_lock, _updating = threading.Lock(), threading.Lock()


def number(version):
    """2.10.0 is newer than 2.9.0, and 2.9 is the same as 2.9.0."""
    n = [int(x) for x in version.split(".")]
    while n and not n[-1]:
        n.pop()
    return tuple(n)


def plain(line):
    """A line of the changelog without links and marks. A link after the last sentence goes, one inside a sentence leaves its words."""
    line = re.sub(r"(?<=[.!?])(,?\s*\[[^\]]*\]\([^)]*\))+\.?$", "", line.strip())
    line = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", line)
    return "".join(part if i % 2 else re.sub(r"(\*{1,2})(\S|\S.*?\S)\1", r"\2", part) for i, part in enumerate(line.split("`")))


def versions(text):
    """[{version, parts: [{name, lines}]}], as they stand in the changelog."""
    found, now = [], None
    for line in text.splitlines():
        if line.startswith("## "):
            head = re.match(r"## v?(\d+(?:\.\d+)*)(?!\S)", line)
            now = {"version": head[1], "parts": []} if head else None
            found += [now] if now else []
        elif now and line.strip():
            title = re.fullmatch(r"\*\*(.+)\*\*", line.strip())
            if title or not now["parts"]:
                now["parts"].append({"name": title[1] if title else "", "lines": []})
            if not title:
                now["parts"][-1]["lines"].append(plain(re.sub(r"^\s*- ", "", line)))
    return found


def managed():
    """Whether ComfyUI Manager made this folder from the Comfy Registry. It notes the files there. A folder that it made with git is like any other with git."""
    return (FOLDER / ".tracking").exists() and not (FOLDER / ".git").exists()


def _get(source):
    with urllib.request.urlopen(urllib.request.Request(source, headers={"User-Agent": "ComfyUI-MAGI2-Mamad"}), timeout=3, context=_context() if source.startswith("https") else None) as got:
        return got.read(2_000_000).decode("utf-8", "replace")


def _fetch():
    global _text, _registry
    source = os.environ.get("MAGI2_HOME_CHANGELOG") or SOURCE        # for tests: a file or another address
    try:
        if managed():
            _registry = json.loads(_get(REGISTRY)).get("latest_version") or {}
        _text = _get(source) if "://" in source else Path(source).read_text("utf-8")
    except Exception as e:                                           # offline: the next try is in an hour
        log.debug("The changelog could not be read: %r", e)


def refresh():
    """Reads the changelog if the last time was an hour ago. Waits 4 s at most: an address that is looked up for longer comes with the next question."""
    global _asked, _thread
    with _lock:
        if _asked is None or time.monotonic() - _asked >= 3600:
            _asked, _thread = time.monotonic(), threading.Thread(target=_fetch, daemon=True, name="magi2-new-version")
            _thread.start()
    _thread.join(4)


def installed():
    """The version in the folder if it is newer than the one that runs."""
    try:
        there = re.search(r'^VERSION = "([\d.]+)"', (FOLDER / "engine" / "report.py").read_text("utf-8"), re.M)[1]
        return there if number(there) > number(VERSION) else None
    except (OSError, TypeError, ValueError):
        return None


def news():
    there, by_manager = installed(), managed()
    new = [v for v in versions(_text) if number(v["version"]) > number(there or VERSION)]
    if not by_manager:
        return {"installed": there, "news": new}
    offered = _registry.get("version") or "0"                        # only what the Manager can install
    checked = _registry.get("status") == "NodeVersionStatusActive"   # by the registry. The Manager's button 'Update' leaves other versions out
    return {"installed": there, "news": [v for v in new if number(v["version"]) <= number(offered)], "manager": MANAGER if checked or not _registry else MANAGER_UNCHECKED}


def obstacle(folder):
    """What to do instead if git can't update this folder, else nothing."""
    if folder.is_symlink():
        return "The folder of these nodes is a link. Update the folder it leads to."
    if not (folder / ".git").exists():
        return MANAGER if (folder / ".tracking").exists() else BY_HAND
    if not installer:
        return "installer.py is missing in the folder of these nodes. Install them again."
    if not shutil.which("git"):
        return "Install git, restart ComfyUI, then press Update again."
    try:
        origin = installer.git("config", "--get-all", "remote.origin.url", folder=folder)
    except Problem:
        origin = ""
    if origin not in (installer.REPO, installer.REPO + ".git"):
        return "This copy does not come from our GitHub page. Update it where you got it."
    if installer.git("rev-parse", "--abbrev-ref", "HEAD", folder=folder) != "main":
        return "This copy is on another branch. Run \"git checkout main\" in the folder of these nodes, then press Update again."
    if installer.git("status", "--porcelain", "--untracked-files=no", folder=folder):
        return "You changed files of these nodes. Run \"git stash\" in their folder to put your changes aside, then press Update again."
    return ""


def update():
    """Only forward, only from our repository. Raises Problem with a sentence for the user."""
    if not _updating.acquire(blocking=False):
        raise Problem("The update is running.")
    try:
        instead = obstacle(FOLDER)
        if instead:
            raise Problem(instead)
        installer.git("-c", "http.lowSpeedLimit=1000", "-c", "http.lowSpeedTime=20", "fetch", "--quiet", "--no-tags", "origin", "main", folder=FOLDER)
        if installer.WINDOWS and installer.in_use(FOLDER) and ".dll" in installer.git("diff", "--name-only", "HEAD", "FETCH_HEAD", folder=FOLDER):
            raise Problem(BY_HAND)                         # Windows doesn't replace a library in use: git would stop halfway
        installer.git("merge", "--quiet", "--ff-only", "FETCH_HEAD", folder=FOLDER)
    finally:
        _updating.release()
    if not installed():
        raise Problem("The new version is not there yet. Try again in a few minutes.")


def here(request):
    """Whether this PC asks, from ComfyUI's own page: not another PC, a tunnel or a website."""
    try:
        host, origin = request.headers.get("Host", ""), request.headers.get("Origin")
        far = ipaddress.ip_address(request.remote)
        return ((getattr(far, "ipv4_mapped", None) or far).is_loopback and urlsplit("//" + host).hostname in ("localhost", "127.0.0.1", "::1")
                and not any(name in request.headers for name in ("X-Forwarded-For", "Forwarded")) and (origin is None or urlsplit(origin).netloc.lower() == host.lower())
                and request.headers.get("Sec-Fetch-Site", "same-origin") in ("same-origin", "none"))
    except ValueError:
        return False


def routes(server):
    """For the page. Nothing in a request is read except who asks."""
    from aiohttp import web

    def wanted(request):
        try:
            return server.user_manager.settings.get_settings(request).get(SETTING, True) is not False
        except Exception:                                            # the page has asked its own setting already
            return True

    @server.routes.get("/magi2_home/version")
    async def version(request):                                      # a page that stayed open over an update notices it: web/reload.js
        return web.json_response({"version": VERSION})

    @server.routes.post("/magi2_home/updates")
    async def look(request):
        if not wanted(request) or server.prompt_queue.get_tasks_remaining():
            return web.json_response({"installed": None, "news": []})
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, refresh)
        return web.json_response(await loop.run_in_executor(None, news))

    @server.routes.post("/magi2_home/update")
    async def install(request):
        try:
            if not here(request):
                raise Problem(f"On the PC that runs ComfyUI: close ComfyUI, then start {START} in the folder of these nodes.")
            if server.prompt_queue.get_tasks_remaining():
                raise Problem("A clip is running. Press Update when it is finished.")
            await asyncio.get_running_loop().run_in_executor(None, update)
            return web.json_response(news())
        except (Problem, OSError) as e:
            return web.json_response({"error": str(e)})
