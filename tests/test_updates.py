"""engine/updates.py: comparing versions, reading the changelog, who may update, and which folders git may update. Without network. python tests/test_updates.py"""
import asyncio, importlib, json, re, shutil, subprocess, sys, tempfile, types, urllib.request
from pathlib import Path
from unittest.mock import patch
ROOT = Path(__file__).resolve().parent.parent
home = Path(tempfile.mkdtemp(prefix="Jürgen & Zoë (1) ")).resolve()


def closed(*a, **k): raise AssertionError("a test reached for the network")


urllib.request.urlopen = closed
pack = types.ModuleType("magi2_pack"); pack.__path__ = [str(ROOT)]; sys.modules["magi2_pack"] = pack
U = importlib.import_module("magi2_pack.engine.updates"); I = U.installer
U.FOLDER = home / "nothing"                                                                                         # never the real folder

# ---- versions
assert U.number("2.10.0") > U.number("2.9.0") and U.number("2.9") == U.number("2.9.0") and U.number("2.8.10") > U.number("2.8.9") and U.number("3") > U.number("2.99.99")

# ---- the changelog
real = (ROOT / "docs/changelog.md").read_text("utf-8"); all_ = U.versions(real)
assert [v["version"] for v in all_] == re.findall(r"^## ([\d.]+)", real, re.M) and all(v["parts"] and all(p["lines"] for p in v["parts"]) for v in all_)
lines = [t for v in all_ for p in v["parts"] for t in p["lines"]]
assert len(lines) > 100 and not [t for t in lines if "](" in t or "`" in t or not t], [t for t in lines if "](" in t]
at = {v["version"]: {p["name"]: p["lines"] for p in v["parts"]} for v in all_}
assert at["2.8.0"]["New"][0] == "Refiner makes a finished clip larger and smoother: 1920×1088 at 25 fps from 896×512."
assert "30 seconds at 1280×720" in " ".join(lines)                                                                 # a link inside a sentence leaves its words
assert U.plain("`2.25*13+4*3` in *Sampler*, see [this](x.md)") == "2.25*13+4*3 in Sampler, see this" and U.plain("Done. [A](a.md), [B](b.md)") == "Done."
assert U.versions("## 2.9.0 (today)\n\n**New**\n\n- a\n\n## Next\n\n- b") == [{"version": "2.9.0", "parts": [{"name": "New", "lines": ["a"]}]}]

# ---- asking: once an hour at most, silent when offline
asked = []


class Got:
    def __init__(self, text): self.text = text
    def __enter__(self): return self
    def __exit__(self, *a): pass
    def read(self, n): return self.text.encode()


def web(answer):
    def urlopen(request, timeout, context):
        asked.append(request)
        assert request.full_url == U.SOURCE and dict(request.header_items()) == {"User-agent": I.NAME} and request.data is None and timeout == 3
        if isinstance(answer, Exception): raise answer
        return Got(answer)
    return patch.object(U.urllib.request, "urlopen", urlopen)


later = "# Changelog\n\n## 99.10.0\n\n**New**\n\n- ten\n\n## 99.9.0\n\n**Fixed**\n\n- nine\n\n" + real.split("\n", 1)[1]
U.os.environ.pop("MAGI2_HOME_CHANGELOG", None)
with web(OSError("offline")): U.refresh(); U.refresh()
assert len(asked) == 1 and not any(v["version"].startswith("99") for v in U.news()["news"])
U._asked -= 3601
with web(later): U.refresh(); U.refresh()
assert len(asked) == 2 and [v["version"] for v in U.news()["news"] if v["version"].startswith("99")] == ["99.10.0", "99.9.0"] and U.VERSION not in [v["version"] for v in U.news()["news"]]
U._asked -= 3601
with web(OSError("offline")): U.refresh()
assert U.news()["news"][0]["version"] == "99.10.0"                                                                  # what is known stays


# ---- the page
def request(remote="127.0.0.1", **headers): return types.SimpleNamespace(remote=remote, headers={"Host": "127.0.0.1:8188", **{k.replace("_", "-"): v for k, v in headers.items()}})


for good in (request(), request("::1", Host="localhost:8188", Origin="http://localhost:8188"), request("::ffff:127.0.0.1", Sec_Fetch_Site="same-origin"), request("::1", Host="[::1]:8188")): assert U.here(good), good
for bad in (request("192.168.1.7"), request(Host="x.trycloudflare.com"), request(X_Forwarded_For="1.2.3.4"), request(Origin="https://evil.example"), request(Origin="null"), request(Sec_Fetch_Site="cross-site"), request(None), request("")): assert not U.here(bad), bad

found, settings, waiting = {}, {}, [0]
def post(path):
    def keep(f): found[path] = f; return f
    return keep
server = types.SimpleNamespace(routes=types.SimpleNamespace(post=post, get=lambda path: post("GET " + path)), prompt_queue=types.SimpleNamespace(get_tasks_remaining=lambda: waiting[0]), user_manager=types.SimpleNamespace(settings=types.SimpleNamespace(get_settings=lambda r: settings)))
fake = types.ModuleType("aiohttp"); fake.web = types.SimpleNamespace(json_response=lambda x: x)
with patch.dict(sys.modules, aiohttp=fake): U.routes(server)
assert set(found) == {"/magi2_home/updates", "/magi2_home/update", "GET /magi2_home/version"}                       # what asks the internet or changes something: POST only
assert asyncio.run(found["GET /magi2_home/version"](request())) == {"version": U.VERSION}
ask = lambda path, r=None: asyncio.run(found["/magi2_home/" + path](r or request()))
U._asked = None; settings[U.SETTING] = False
assert ask("updates") == {"installed": None, "news": []} and U._asked is None                                       # switched off: no request at all, closed() would tell
settings.clear(); waiting[0] = 1
assert not ask("updates")["news"] and U._asked is None and "clip is running" in ask("update")["error"]
waiting[0] = 0
with web(later): assert ask("updates")["news"][0] == {"version": "99.10.0", "parts": [{"name": "New", "lines": ["ten"]}]}
with patch.object(U, "update", closed): assert U.START in ask("update", request("192.168.1.7"))["error"]
script = (ROOT / "web/updates.js").read_text("utf-8")
assert f'"{U.SETTING}"' in script and "defaultValue: true" in script

# ---- the folder
copy = home / "custom_nodes" / I.NAME; (copy / "engine").mkdir(parents=True); U.FOLDER = copy
assert ask("update")["error"] == U.BY_HAND                                                                          # a ZIP
(copy / ".tracking").touch(); assert ask("update")["error"] == U.MANAGER and U.managed()
# made by ComfyUI Manager: only what the registry has, and what to press there
text = U._text


def both(version, status="NodeVersionStatusActive"):
    def urlopen(request, timeout, context):
        asked.append(request.full_url)
        return Got(later if request.full_url == U.SOURCE else json.dumps({"latest_version": {"version": version, "status": status}}))
    return patch.object(U.urllib.request, "urlopen", urlopen)


for version, status, seen, says in (("99.9.0", "NodeVersionStatusActive", ["99.9.0"], U.MANAGER), ("99.10.0", "NodeVersionStatusFlagged", ["99.10.0", "99.9.0"], U.MANAGER_UNCHECKED), ("99.10.0", "NodeVersionStatusPending", ["99.10.0", "99.9.0"], U.MANAGER_UNCHECKED), (U.VERSION, "NodeVersionStatusActive", [], U.MANAGER)):
    U._asked, U._registry = None, {}; asked.clear()
    with both(version, status): got = ask("updates")
    assert asked == [U.REGISTRY, U.SOURCE] and [v["version"] for v in got["news"]] == seen and got["manager"] == says, got
U._asked, U._registry = None, {}
with web(OSError("offline")): assert not ask("updates")["news"]                                                    # the registry does not answer: nothing is promised
assert U.REGISTRY.endswith("/" + re.search(r'^name = "(.+)"', (ROOT / "pyproject.toml").read_text("utf-8"), re.M)[1])
(copy / ".git").mkdir(); assert not U.managed() and "manager" not in U.news()                                      # the Manager's "nightly" is a git folder
U._text, U._registry = text, {}
shutil.rmtree(copy)
if shutil.which("git"):
    def g(folder, *a): return subprocess.run(["git", "-C", str(folder), "-c", "user.name=x", "-c", "user.email=x@x", *a], check=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL).stdout.decode().strip()
    source, bare = home / "source", home / "bare.git"; (source / "engine").mkdir(parents=True)
    def release(version):
        (source / "engine/report.py").write_text(f'"""x"""\nVERSION = "{version}"   # as\n'); g(source, "add", "."); g(source, "commit", "-qm", version); g(source, "push", "-q", str(bare), "main")
    g(home, "init", "-q", "--bare", "-b", "main", str(bare)); g(source, "init", "-qb", "main"); release(U.VERSION)
    g(home, "clone", "-q", "--depth", "1", bare.as_uri(), str(copy))                                                # as the installer does it
    head = lambda: g(copy, "rev-parse", "HEAD")
    first = head()
    with patch.object(I, "REPO", bare.as_uri()):
        assert "few minutes" in ask("update")["error"] and head() == first                                          # nothing new there
        release("99.9.0"); release("99.10.0")
        (copy / "engine/report.py").write_text("mine"); assert "git stash" in ask("update")["error"] and (copy / "engine/report.py").read_text() == "mine"; g(copy, "checkout", "-q", ".")
        g(copy, "checkout", "-qb", "mine"); assert "another branch" in ask("update")["error"]; g(copy, "checkout", "-q", "main")
        for url in ("https://github.com/someone/ComfyUI-MAGI2-Mamad", bare.as_uri() + "x"):
            g(copy, "remote", "set-url", "origin", url); assert "GitHub page" in ask("update")["error"]
        g(copy, "remote", "remove", "origin"); assert "GitHub page" in ask("update")["error"]; g(copy, "remote", "add", "origin", bare.as_uri())
        with patch.object(U.shutil, "which", return_value=None): assert "Install git" in ask("update")["error"]
        link = home / "link"; link.symlink_to(copy)
        with patch.object(U, "FOLDER", link): assert "is a link" in ask("update")["error"]
        with U._updating: assert "is running" in ask("update")["error"]
        assert head() == first and not U.installed()
        (copy / "my notes.txt").write_text("mine")
        with patch.object(I, "WINDOWS", True), patch.object(I, "in_use", return_value=True): assert ask("update") == {"installed": "99.10.0", "news": []}      # a library in use is no obstacle if the update has none
        assert head() == g(source, "rev-parse", "HEAD") and (copy / "my notes.txt").exists() and not U.obstacle(copy)
        (source / "engine/reader.dll").write_text("x"); release("99.11.0"); before = head()
        with patch.object(I, "WINDOWS", True), patch.object(I, "in_use", return_value=True): assert ask("update")["error"] == U.BY_HAND and head() == before
        g(copy, "commit", "--allow-empty", "-qm", "mine"); own = head()                                             # commits of the user's: never merged
        assert "git" in ask("update")["error"] and head() == own and not g(copy, "status", "--porcelain", "--untracked-files=no")
shutil.rmtree(home, ignore_errors=True)
print("updates: ok")
