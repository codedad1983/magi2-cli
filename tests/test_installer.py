"""installer.py: finds ComfyUI (portable, Desktop, own folder), its Python, installs with git or as a ZIP, updates, keeps what the user changed, goes on after a stop. python tests/test_installer.py"""
import contextlib, http.server, importlib.util, io, json, os, shutil, subprocess, sys, tempfile, threading, types, zipfile
from pathlib import Path
from unittest.mock import patch
ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("installer", ROOT / "installer.py")
I = importlib.util.module_from_spec(spec); spec.loader.exec_module(I)
I.time = types.SimpleNamespace(sleep=lambda s: None, strftime=__import__("time").strftime)
home = Path(tempfile.mkdtemp(prefix="Jürgen & Zoë (1) ")).resolve()


def comfy(folder):
    folder.mkdir(parents=True)
    for f in ("main.py", "folder_paths.py"): (folder / f).touch()
    return folder


def python(folder):
    p = folder / ("python.exe" if I.WINDOWS else "bin/python"); p.parent.mkdir(parents=True); p.touch(); return p


def fails(f, *words):
    try: f()
    except I.Problem as e: assert all(w in str(e) for w in words), e
    else: raise AssertionError("no error")


def zipped(files):
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        for name, text in files.items(): z.writestr(f"{I.NAME}-main/{name}", text)
    return b.getvalue()


# ---- finding
portable = comfy(home / "AI" / "ComfyUI_windows_portable" / "ComfyUI"); embedded = python(portable.parent / "python_embeded")
own = comfy(home / "ComfyUI"); venv = python(own / ".venv")
with patch.object(I, "desktop", return_value=None):
    found = I.search([], [home, home / "AI"])
    assert {c.base for c in found} == {portable, own}, found
    assert len(I.search([portable / "custom_nodes" / I.NAME, portable], [home / "AI"])) == 1                         # found twice, listed once
    assert I.named(f'"{portable.parent}"').home == portable and I.named(own).home == own                             # dragged into the window: with quotes
    fails(lambda: I.named(home / "nothing"), "no ComfyUI")
    with patch.dict(os.environ): 
        for k in ("VIRTUAL_ENV", "CONDA_PREFIX"): os.environ.pop(k, None)
        assert I.Comfy(portable).pythons()[0] == embedded and I.Comfy(own).pythons()[0] == venv
fails(lambda: I.choose([], True), "--comfyui"); fails(lambda: I.choose(found, True), str(own), str(portable))
with patch("builtins.input", side_effect=["x", "9", "2"]), contextlib.redirect_stdout(io.StringIO()): assert I.choose(found, False) is found[1]
with patch("builtins.input", side_effect=EOFError), contextlib.redirect_stdout(io.StringIO()): fails(lambda: I.choose(found, False), "Nobody")

# ComfyUI Desktop: nodes and models in the user's folder, the program in the app
base, app = home / "Dokumente" / "Comfy Üser", comfy(home / "Programs" / "@comfyorgcomfyui-electron" / "resources" / "ComfyUI"); python(base / ".venv")
config = home / "config" / "ComfyUI"; config.mkdir(parents=True); (config / "config.json").write_text(json.dumps({"basePath": str(base)}, ensure_ascii=False), "utf-8"); (config / "extra_models_config.yaml").touch()
with patch.dict(os.environ, APPDATA=str(config.parent), XDG_CONFIG_HOME=str(config.parent), LOCALAPPDATA=str(home)):
    d = I.desktop(); assert (d.home, d.base, d.nodes) == (app, base, base / "custom_nodes")
    assert d.arguments == ["--base-directory", str(base), "--extra-model-paths-config", str(config / "extra_models_config.yaml")] and d.pythons()[0].is_relative_to(base / ".venv")
    assert I.named(base).base == base and I.named(app).base == base
    assert [c.base for c in I.search([], [app.parent])] == [base]                                                     # never into the program's own folder
    (config / "config.json").write_text("{"); assert I.desktop() is None

# ---- its Python
with patch.object(I, "probe", side_effect=lambda p: {"torch": "2.9"} if p == venv else {"torch": None}): assert I.python_of(I.Comfy(own))[0] == venv
with patch.object(I, "probe", return_value=None): fails(lambda: I.python_of(I.Comfy(own)), "--python"); fails(lambda: I.python_of(I.Comfy(own), "x"), "x has no")
assert I.probe(sys.executable)["python"] == sys.version.split()[0] and I.probe(home / "nothing") is None
assert "driver" in I.advice(dict(card=None, cuda="12.8")) and "12.8" in I.advice(dict(card="x", cuda="12.6")) and not I.advice(dict(card="x", cuda="13.0")) and "PyTorch for" in I.advice(dict(card=None, cuda=None))

# ---- the nodes as a ZIP, from a small server on this PC
answers = []


class Hub(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        code, data, size = answers.pop(0) if len(answers) > 1 else answers[0]
        self.send_response(code); self.send_header("Content-Length", str(size or len(data))); self.end_headers(); self.wfile.write(data)
    def log_message(self, *a): pass


server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Hub); threading.Thread(target=server.serve_forever, daemon=True).start()
url = f"http://127.0.0.1:{server.server_port}/x.zip"; one = zipped({"nodes.py": "1", "engine/a.py": "1", "gone.py": "1"}); two = zipped({"nodes.py": "2", "engine/a.py": "2", "new.py": "2"})
nodes = own / "custom_nodes"; nodes.mkdir(); target = nodes / I.NAME
assert I.how(nodes, True)[0] == "clone" and I.how(nodes, False)[0] == "unpack"
answers[:] = [(500, b"", 0), (200, one[:50], len(one)), (200, one, 0)]                                                # an error, then cut off, then right
assert I.unpack(target, url) is None and (target / "gone.py").exists()
(target / "mine.json").write_text("mine"); (target / "engine/__pycache__").mkdir(); (target / "engine/__pycache__/a.pyc").touch()
I.beside(target, "new").mkdir(); (I.beside(target, "new") / "half").touch()                                          # an earlier start was interrupted
answers[:] = [(200, two, 0)]
assert I.how(nodes, True)[:2] == ("unpack", target) and I.unpack(target, url) is None
assert (target / "nodes.py").read_text() == "2" and (target / "new.py").exists() and not (target / "gone.py").exists() and (target / "mine.json").read_text() == "mine"
assert [p.name for p in nodes.iterdir()] == [I.NAME]
(target / "engine/a.py").write_text("changed by the user")
kept = I.unpack(target, url); assert kept.name.endswith(".disabled") and (kept / "engine/a.py").read_text() == "changed by the user" and (target / "engine/a.py").read_text() == "2"
(target / "engine/a.py").write_text("again"); again = I.unpack(target, url); assert again != kept and kept.exists() and (again / "engine/a.py").read_text() == "again"        # the first one stays too
fails(lambda: I.unpack(target, "http://127.0.0.1:9/x"), "GitHub"); assert (target / "nodes.py").read_text() == "2"
answers[:] = [(200, zipped({"../../evil.py": "x"}), 0)]; fails(lambda: I.unpack(target, url), "Unexpected"); assert not (own / "evil.py").exists()
answers[:] = [(200, zipped({"readme": "x"}), 0)]; fails(lambda: I.unpack(target, url), "does not hold"); assert (target / "nodes.py").read_text() == "2"

# Windows: something holds the folder for a moment, or ComfyUI runs
answers[:], real, count = [(200, two, 0)], os.rename, [0]


def held(times):
    def rename(a, b):
        count[0] += 1
        if count[0] <= times: raise PermissionError(13, "in use")
        return real(a, b)
    count[0] = 0
    return patch.object(I.os, "rename", rename)


with held(3): I.unpack(target, url)
with held(99): fails(lambda: I.unpack(target, url), "Close ComfyUI")
assert (target / "nodes.py").read_text() == "2"
with patch.object(I, "in_use", return_value=True): fails(lambda: I.install("unpack", target), "running")
for name, word in ((".tracking", "Manager"),):
    (target / name).touch(); assert I.how(nodes, True)[0] == "keep" and word in I.how(nodes, True)[2]; (target / name).unlink()
shutil.rmtree(target); target.mkdir(); fails(lambda: I.how(nodes, True), "Rename it"); target.rmdir()

# ---- with git
if shutil.which("git"):
    source = home / "source"; source.mkdir()
    def commit(text):
        (source / "nodes.py").write_text(text); g("add", "."); g("-c", "user.name=x", "-c", "user.email=x@x", "commit", "-qm", text)
    def g(*a): subprocess.run(["git", "-C", str(source), *a], check=True, stdout=subprocess.DEVNULL)
    g("init", "-qb", "main"); commit("1")
    with patch.object(I, "REPO", source.as_uri()), contextlib.redirect_stdout(io.StringIO()):
        I.beside(target, "new").mkdir(exist_ok=True); I.install(*I.how(nodes, True)[:2]); assert (target / "nodes.py").read_text() == "1"
        commit("2"); assert I.how(nodes, True)[0] == "pull"; I.install("pull", target); assert (target / "nodes.py").read_text() == "2"
        assert I.how(nodes, False)[0] == "keep"
        (target / "nodes.py").write_text("mine"); assert I.how(nodes, True)[0] == "keep" and "changed" in I.how(nodes, True)[2]
        subprocess.run(["git", "-C", str(target), "checkout", "-q", "."]); subprocess.run(["git", "-C", str(target), "checkout", "-qb", "mine"]); assert "branch" in I.how(nodes, True)[2]

# ---- all of it: a dry run changes nothing, a question can be answered with no, a run hands on to download.py
shutil.rmtree(target, ignore_errors=True); had = dict(python="3.12", torch="2.9", cuda="12.8", card="RTX 4060", gb=8, missing=["av"]); calls = []
def program(c, **k): calls.append([str(x) for x in c]); return types.SimpleNamespace(returncode=0)
def run(*a):
    calls.clear()
    with contextlib.redirect_stdout(io.StringIO()) as out, patch.object(I, "probe", return_value=had), patch.object(I, "desktop", return_value=None), patch.object(I, "ZIP", url), patch.object(I.shutil, "which", return_value=None), \
            patch.object(I.subprocess, "run", program):
        code = I.run(*I.options(["--comfyui", str(own), *a]))
    return code, out.getvalue()
before = sorted(home.rglob("*")); code, said = run("--dry-run"); assert code == 0 and not calls and "Nothing was changed" in said and "RTX 4060, 8 GB" in said and "Install av" in said and sorted(home.rglob("*")) == before
with patch("builtins.input", return_value="n"): assert run()[0] == 0 and not calls and not target.exists()
answers[:] = [(200, two, 0)]; code, said = run("--yes", "--weights", "qtip"); assert code == 0 and target.exists() and len(calls) == 2, said
assert calls[0][2:] == ["-m", "pip", "install", "av"] and calls[1][-3:] == ["--weights", "qtip", "--yes"] and calls[1][2] == str(target / "download.py")
assert "install.py" not in {p.name for p in ROOT.iterdir()}                                                           # ComfyUI Manager would start it by itself
for bat in ROOT.glob("*.bat"): bat.read_bytes().decode("ascii")
shutil.rmtree(home)
print("installer: ok")
