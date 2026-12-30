"""Installs or updates the MAGI-2 nodes in ComfyUI, then downloads the weights that fit. Started again, it goes on where it stopped.

    python3 installer.py                       finds ComfyUI and asks before it changes anything
    python3 installer.py --dry-run             shows what it would do
    python3 installer.py --comfyui FOLDER      this ComfyUI

On Windows, double-click install_windows.bat. Any Python from 3.8 will do. Files come from GitHub, PyPI and Hugging Face only."""
import argparse
import hashlib
import json
import os
import shutil
import ssl
import string
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

NAME, WINDOWS = "ComfyUI-MAGI2-Mamad", os.name == "nt"
REPO = "https://github.com/mamad8c/" + NAME
ZIP = REPO + "/archive/refs/heads/main.zip"
NOTE = ".installed.json"                                             # what we unpacked: path -> SHA-256
NEEDS = {**{name: name for name in ("numpy", "safetensors", "einops", "scipy", "psutil", "aiohttp", "av")}, "PIL": "Pillow"}      # module -> package. PyTorch belongs to ComfyUI
PROBE = """import importlib.util as u, json, sys
r = dict(python=sys.version.split()[0], missing=[m for m in %r if not u.find_spec(m)], torch=None, cuda=None, card=None, gb=0)
try:
    import torch
    r.update(torch=torch.__version__, cuda=torch.version.cuda)
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        r.update(card=p.name, gb=round(p.total_memory / 2**30))
except Exception as e:
    r["error"] = repr(e)
print("MAGI2" + json.dumps(r))""" % (list(NEEDS),)


class Problem(Exception):
    """Its text is for the user."""


# ---- finding ComfyUI

class Comfy:
    """home: its program (main.py, folder_paths.py). base: its custom_nodes and models, another folder in the Desktop app. arguments: what its start needs to find the models."""
    def __init__(self, home, base=None, arguments=()):
        self.home, self.base, self.arguments = Path(home), Path(base or home), list(arguments)

    nodes = property(lambda self: self.base / "custom_nodes")

    def pythons(self):
        """The Pythons that may run it, the likeliest first."""
        inside = ("python.exe", "Scripts/python.exe") if WINDOWS else ("bin/python",)
        places = [self.home.parent / "python_embeded", self.home.parent / "python_embedded"]
        places += [folder / name for folder in dict.fromkeys((self.base, self.home, self.home.parent)) for name in (".venv", "venv", "env")]
        places += [Path(os.environ[key]) for key in ("VIRTUAL_ENV", "CONDA_PREFIX") if os.environ.get(key)]
        found = [*(place / name for place in places for name in inside), Path(sys.executable)]
        found += [Path(p) for p in map(shutil.which, ("python3", "python")) if p and "WindowsApps" not in p]
        return [p for p in dict.fromkeys(found) if is_file(p)]


def is_file(path):
    try:
        return Path(path).is_file()
    except OSError:                                                  # a drive that is gone, a folder that is closed to us
        return False


def is_comfy(folder):
    return is_file(Path(folder, "folder_paths.py")) and is_file(Path(folder, "main.py"))


def desktop():
    """ComfyUI Desktop: its program lies beside the app, nodes and models in a folder that the user chose."""
    config = Path(os.environ.get("APPDATA") or "-") if WINDOWS else Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    try:
        base = Path(json.loads((config / "ComfyUI" / "config.json").read_text("utf-8-sig"))["basePath"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    apps = Path(os.environ.get("LOCALAPPDATA") or "-", "Programs")
    paths = config / "ComfyUI" / "extra_models_config.yaml"
    arguments = ["--base-directory", str(base), *(["--extra-model-paths-config", str(paths)] if is_file(paths) else [])]
    for home in (base / "ComfyUI", apps / "ComfyUI/resources/ComfyUI", apps / "@comfyorgcomfyui-electron/resources/ComfyUI", Path("/opt/ComfyUI/resources/ComfyUI")):
        if is_comfy(home):
            return Comfy(home, base, arguments)
    return None


def drives():
    """Windows: the fixed drives. Not the network, which can take a minute to answer."""
    import ctypes
    kernel = ctypes.windll.kernel32
    kernel.SetErrorMode(1)                                           # no window about an empty card reader
    return [Path(f"{letter}:\\") for i, letter in enumerate(string.ascii_uppercase) if kernel.GetLogicalDrives() >> i & 1 and kernel.GetDriveTypeW(f"{letter}:\\") == 3]


def places():
    home = Path.home()
    near = [p for start in (Path.cwd(), Path(__file__).absolute().parent) for p in (start, *start.parents)]
    wide = [home, *(home / name for name in ("Desktop", "Documents", "Downloads", "AI", "ai", "apps", "projects", "git"))]
    wide += [p for d in drives() for p in (d, d / "AI", d / "Apps", d / "Programs", d / "Tools")] if WINDOWS else map(Path, ("/opt", "/data", "/mnt", "/srv"))
    return near, wide


def search(near, wide):
    """Every ComfyUI in these folders and up to two levels below."""
    found = []

    def look(folder, depth):
        if is_comfy(folder):
            found.append(Comfy(folder))
        elif depth:
            try:
                inside = sorted(p for p in Path(folder).iterdir() if "comfy" in p.name.lower())
            except OSError:
                return
            for p in inside:
                look(p, depth - 1)
    for p in near:
        look(p, 0)
        look(p / "ComfyUI", 0)
    app = desktop()
    if app:
        found.append(app)
    for p in wide:
        look(p, 2)
    once = {}
    for c in found:
        if not app or c is app or not same(c.home, app.home):        # the Desktop app's program alone is no place for nodes
            once.setdefault(os.path.normcase(os.path.realpath(c.base)), c)
    return list(once.values())


def same(a, b):
    return os.path.normcase(os.path.realpath(a)) == os.path.normcase(os.path.realpath(b))


def named(folder):
    """The ComfyUI that the user names: its own folder, or the one that holds it, as in ComfyUI portable."""
    folder = Path(os.path.expandvars(str(folder).strip().strip('"\''))).expanduser().absolute()
    app = desktop()
    if app and (same(folder, app.base) or same(folder, app.home)):
        return app
    for p in (folder, folder / "ComfyUI"):
        if is_comfy(p):
            return Comfy(p)
    raise Problem(f"There is no ComfyUI in {folder}.")


# ---- the user

def answer(question, otherwise):
    try:
        return input(question).strip()
    except EOFError:
        raise Problem(otherwise) from None


def choose(found, silent):
    if len(found) == 1:
        return found[0]
    if not found:
        if silent:
            raise Problem("ComfyUI was not found. Add --comfyui FOLDER.")
        return named(answer("ComfyUI was not found. Drag its folder into this window and press Enter: ", "ComfyUI was not found. Add --comfyui FOLDER."))
    if silent:
        raise Problem("There are several ComfyUIs. Add --comfyui with one of them:\n  " + "\n  ".join(str(c.base) for c in found))
    print("Which ComfyUI?")
    for i, c in enumerate(found, 1):
        print(f"  {i}  {c.base}")
    while True:
        n = answer(f"Number [1 to {len(found)}]: ", "Nobody answers here. Add --comfyui FOLDER.")
        if n.isdigit() and 1 <= int(n) <= len(found):
            return found[int(n) - 1]


# ---- its Python

def environment():
    """Without what belongs to the Python that runs this script."""
    return {**{k: v for k, v in os.environ.items() if k not in ("PYTHONHOME", "PYTHONPATH", "__PYVENV_LAUNCHER__")}, "PYTHONUTF8": "1"}


def probe(python):
    """What this Python has, or None if it does not run."""
    try:
        out = subprocess.run([str(python), "-s", "-c", PROBE], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=180, env=environment()).stdout.decode("utf-8", "replace")
        return json.loads(next(line for line in out.splitlines() if line.startswith("MAGI2"))[5:])
    except (OSError, subprocess.SubprocessError, StopIteration, ValueError):
        return None


def python_of(comfy, chosen=None):
    """The first Python that has PyTorch."""
    for p in [Path(chosen)] if chosen else comfy.pythons():
        has = probe(p)
        if has and has["torch"]:
            return p, has
    raise Problem(f"{chosen} has no PyTorch." if chosen else "ComfyUI's Python was not found. Add --python with the Python that runs ComfyUI.")


# ---- the nodes

def git(*arguments, folder=None):
    done = subprocess.run(["git", *(["-C", str(folder)] if folder else []), *arguments], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env={**os.environ, "GIT_TERMINAL_PROMPT": "0"})
    text = done.stdout.decode("utf-8", "replace").strip()
    if done.returncode:
        raise Problem(f"git: {text}")
    return text


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def noted(folder):
    try:
        return json.loads((folder / NOTE).read_text("utf-8"))
    except (OSError, ValueError):
        return {}


def in_use(folder):
    """Windows keeps a library locked as long as ComfyUI runs."""
    for library in folder.glob("engine/*.dll"):
        try:
            with open(library, "r+b"):
                pass
        except PermissionError:
            return True
        except OSError:
            pass
    return False


def existing(nodes):
    """The folder with our nodes. Its name can have other capitals, or -main at the end, as in a ZIP from GitHub."""
    try:
        return next((p for p in sorted(nodes.iterdir()) if p.name.lower() in (NAME.lower(), NAME.lower() + "-main") and is_file(p / "nodes.py")), None)
    except OSError:
        return None


def how(nodes, has_git):
    """(what to do, its folder, the sentence for the user)"""
    old = existing(nodes)
    if not old:
        if os.path.lexists(nodes / NAME):
            raise Problem(f"{nodes / NAME} is there, but does not hold the nodes. Rename it, then start this again.")
        return ("clone" if has_git else "unpack"), nodes / NAME, f"Install the nodes into {nodes / NAME}"
    if old.is_symlink():
        return "keep", old, f"The nodes stay as they are: {old} is a link"
    if (old / ".git").exists():
        if not has_git:
            return "keep", old, f"The nodes stay as they are: git is needed to update {old}"
        try:
            changed, branch = git("status", "--porcelain", "--untracked-files=no", folder=old), git("rev-parse", "--abbrev-ref", "HEAD", folder=old)
        except Problem as e:
            return "keep", old, f"The nodes stay as they are. {e}"
        if changed or branch != "main":
            return "keep", old, f"The nodes stay as they are: {'you changed files' if changed else 'another branch is checked out'} in {old}"
        return "pull", old, f"Update the nodes in {old}"
    if (old / ".tracking").exists():
        return "keep", old, "The nodes came with ComfyUI Manager: update them there"
    return "unpack", old, f"Update the nodes in {old}"


def context():
    c = ssl.create_default_context()
    try:
        import certifi
        c.load_verify_locations(certifi.where())
    except Exception:
        pass
    return c


def fetch(url, file):
    for left in (3, 2, 1, 0):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": NAME}), timeout=30, context=context() if url.startswith("https") else None) as got:
                file.seek(0)
                file.truncate()
                shutil.copyfileobj(got, file)
                size = got.headers.get("Content-Length")
                if size and int(size) != file.tell():
                    raise ConnectionError("the connection broke off")
                return
        except OSError as e:
            if not left:
                raise Problem(f"GitHub does not answer: {e}. Try again later.") from None
            time.sleep(2)


def move(a, b):
    """Windows: a virus scanner or the search holds new files for a moment."""
    for left in range(9, -1, -1):
        try:
            return os.rename(a, b)
        except PermissionError:
            if not left:
                raise Problem(f"{a} is in use. Close ComfyUI, then start this again.") from None
            time.sleep(1)


def beside(target, word):
    return target.with_name(f"{target.name}.{word}.disabled")        # ComfyUI skips folders with this end


def clear(folder):
    """Removes what an interrupted start left. git writes files that Windows does not delete at once."""
    def writable(remove, path, _):
        os.chmod(path, 0o700)
        remove(path)
    if folder.exists():
        shutil.rmtree(folder, onerror=writable)


def unpack(target, url=ZIP):
    """Puts the new nodes beside the old ones, then changes the names. Returns the folder with the old ones if the user changed something in it."""
    new, old = beside(target, "new"), beside(target, "old")
    n = 1
    while old.exists():                                              # kept earlier
        n += 1
        old = beside(target, f"old{n}")
    clear(new)
    with tempfile.TemporaryFile() as f:
        fetch(url, f)
        with zipfile.ZipFile(f) as z:
            for item in z.infolist():
                parts = item.filename.split("/")[1:]                 # without the first folder, NAME-main
                if item.is_dir() or not parts:
                    continue
                if any(p in ("", "..") or "\\" in p or ":" in p for p in parts):
                    raise Problem(f"Unexpected name in the ZIP: {item.filename}")
                path = new.joinpath(*parts)
                path.parent.mkdir(parents=True, exist_ok=True)
                with z.open(item) as a, open(path, "wb") as b:
                    shutil.copyfileobj(a, b)
    if not is_file(new / "nodes.py"):
        raise Problem("The ZIP from GitHub does not hold the nodes. Try again later.")
    files = {p.relative_to(new).as_posix(): sha(p) for p in sorted(new.rglob("*")) if p.is_file()}
    (new / NOTE).write_text(json.dumps(files, indent=0), "utf-8")
    keep = False
    if target.exists():
        before = noted(target)
        for p in target.rglob("*"):
            name = p.relative_to(target).as_posix()
            if not p.is_file() or name == NOTE or "__pycache__" in p.parts:
                continue
            if name not in files and name not in before:             # a file of the user's: it comes along
                (new / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, new / name)
            elif sha(p) not in (before.get(name), files.get(name)):
                keep = True
        move(target, old)
    try:
        move(new, target)
    except BaseException:
        if old.exists() and not target.exists():
            move(old, target)
        raise
    if old.exists() and not keep:
        shutil.rmtree(old, ignore_errors=True)
    return old if keep else None


def install(what, target):
    if what in ("pull", "unpack") and target.exists() and in_use(target):
        raise Problem("ComfyUI is running. Close it, then start this again.")
    if what == "clone":
        clear(beside(target, "new"))
        git("clone", "--depth", "1", REPO, str(beside(target, "new")))
        move(beside(target, "new"), target)
    elif what == "pull":
        print(git("pull", "--ff-only", folder=target).splitlines()[-1])
    elif what == "unpack":
        old = unpack(target)
        if old:
            print(f"Changed files of the nodes are kept in {old}")


# ---- all of it

def advice(has):
    """What will not work, before the weights are downloaded."""
    if not has["card"]:
        return "PyTorch finds no NVIDIA card. Install driver 580 or newer" + ("" if has["cuda"] else ", and PyTorch for CUDA 12.8 or newer") + "."
    if has["cuda"] and tuple(map(int, has["cuda"].split(".")[:2])) < (12, 8):
        return f"PyTorch is made for CUDA {has['cuda']}. The nodes need 12.8 or newer: update ComfyUI with its dependencies."
    return ""


def options(arguments=None):
    p = argparse.ArgumentParser(description="Installs or updates the MAGI-2 nodes in ComfyUI, then downloads the weights that fit.", epilog="These go to download.py: --weights ours, qtip or mix, --folder FOLDER, --lora.")
    p.add_argument("--comfyui", help="ComfyUI's folder")
    p.add_argument("--python", help="the Python that runs ComfyUI")
    p.add_argument("--dry-run", action="store_true", help="only show what would happen")
    p.add_argument("--no-weights", action="store_true", help="only the nodes")
    p.add_argument("--yes", action="store_true", help="don't ask")
    return p.parse_known_args(arguments)


def run(given, rest):
    print("Looking for ComfyUI ...", flush=True)
    comfy = named(given.comfyui) if given.comfyui else choose(search(*places()), given.yes or given.dry_run)
    python, has = python_of(comfy, given.python)
    print(f"ComfyUI   {comfy.base}\nPython    {python} ({has['python']}, PyTorch {has['torch']})\nCard      {has['card'] or 'none'}" + (f", {has['gb']} GB" if has["card"] else ""))
    if advice(has):
        print("Note      " + advice(has))
    missing = [NEEDS[m] for m in has["missing"]]
    what, target, says = how(comfy.nodes, bool(shutil.which("git")))
    if WINDOWS and len(str(beside(target, "new"))) + 70 > 255:       # 70: our longest file name with its folders
        print("Note      The path of this folder is very long. If the nodes fail, move ComfyUI to a shorter one, such as C:\\ComfyUI.")
    print("\n" + "\n".join([f"- {says}", *([f"- Install {', '.join(missing)} from PyPI"] if missing else []), *([] if given.no_weights else ["- Show which weights fit, and ask before the download"])]))
    weights = [str(python), "-s", str(target / "download.py"), "--comfyui", str(comfy.home), *rest, *comfy.arguments]
    if given.dry_run:
        if not given.no_weights and is_file(target / "download.py") and "--dry-run" in (target / "download.py").read_text("utf-8"):
            print(flush=True)
            subprocess.run([*weights, "--dry-run"], env=environment())
        print("\nNothing was changed.")
        return 0
    if (what != "keep" or missing) and not given.yes and answer("\nGo on? [Y/n] ", "Nobody answers here. Add --yes.").lower() not in ("", "y", "yes"):
        return 0
    if what != "keep":
        try:
            comfy.nodes.mkdir(parents=True, exist_ok=True)
            install(what, target)
        except OSError as e:
            raise Problem(f"{comfy.nodes} cannot be written: {e}") from None
    if missing and subprocess.run([str(python), "-s", "-m", "pip", "install", *missing], env=environment()).returncode:
        raise Problem("pip failed. Its message is above.")
    print("The nodes are installed." + (" Restart ComfyUI." if what != "keep" else ""), flush=True)
    if given.no_weights:
        return 0
    print(flush=True)
    return subprocess.run([*weights, *(["--yes"] if given.yes else [])], env=environment()).returncode


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")                     # an old console has no letter for every folder
    try:
        return run(*options())
    except Problem as e:
        print(f"\n{e}")
        return 1
    except KeyboardInterrupt:
        print("\nStopped. Start it again to go on.")
        return 130


if __name__ == "__main__":
    sys.exit(main())
