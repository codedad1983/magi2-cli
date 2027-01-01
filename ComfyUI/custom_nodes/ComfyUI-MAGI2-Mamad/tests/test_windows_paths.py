"""What is special on Windows, tried on any system: held files, long paths, a drive that is gone, consoles without umlauts. python tests/test_windows_paths.py"""
import importlib, ntpath, os, subprocess, sys, tempfile, types
from pathlib import Path
from unittest.mock import patch
ROOT = Path(__file__).resolve().parent.parent
pack = types.ModuleType("magi2_pack"); pack.__path__ = [str(ROOT)]; sys.modules["magi2_pack"] = pack
S, D = importlib.import_module("magi2_pack.engine.system"), importlib.import_module("magi2_pack.engine.download")
home = Path(tempfile.mkdtemp(prefix="Zoë "))

# a virus scanner holds the new file for a moment
real, count = os.replace, [0]


def held(times):
    count[0] = 0
    def replace(a, b):
        count[0] += 1
        if count[0] <= times: raise PermissionError(13, "in use")
        return real(a, b)
    return patch.object(os, "replace", replace)


new, old = home / "x.new", home / "x"
new.write_text("1")
with held(3), patch.object(S, "WINDOWS", True): S.replace(new, old, wait=0)
assert old.read_text() == "1" and count == [4]
for windows, tries in ((True, 10), (False, 1)):                                                                       # Linux: no waiting for nothing
    new.write_text("2")
    with held(99), patch.object(S, "WINDOWS", windows):
        try: S.replace(new, old, wait=0)
        except PermissionError: assert count == [tries]
        else: raise AssertionError

# long paths
with patch.object(S, "WINDOWS", True), patch.object(S.os.path, "abspath", ntpath.abspath):
    deep = "D:\\Modelle Zoë\\" + "\\".join(["long folder"] * 22) + "\\x.safetensors"
    assert S.long("D:\\x") == "D:\\x" and S.long(deep) == "\\\\?\\" + deep == S.long(S.long(deep))
    assert S.long("\\\\nas" + deep[2:]) == "\\\\?\\UNC\\nas" + deep[2:]
assert S.long("/" + "x" * 300) == "/" + "x" * 300

# the note of a download cannot be written while something reads it: the download goes on
file = D.File("a.bin", "vae", 100, "0" * 64, ("a/b", "c"), "a.bin", "")
part = D.Part(file, str(home), types.SimpleNamespace(is_set=lambda: False)); part._resume(); part._note()
with patch.object(D, "_replace", side_effect=PermissionError): part._note()
assert D._noted(part.path)["sha"] == file.sha

# extra_model_paths.yaml names a drive that is unplugged
stat, usage, isdir = os.stat, D.shutil.disk_usage, os.path.isdir
gone = str(home / "Z")
def dead(f): return str(f).startswith(gone)
def no(f, *a, **k):
    if dead(f): raise FileNotFoundError(2, "gone", f)
    return stat(f, *a, **k)
there = dict(have=set(), broken=set(), folders={**{kind: [gone + "/" + kind, str(home / kind)] for kind in ("diffusion_models", "text_encoders", "vae", "loras")}, "magi2": [str(home / "magi2")]})
with patch.object(D.os, "stat", no), patch.object(D.os.path, "isdir", lambda f: not dead(f) and isdir(f)), patch.object(D.os.path, "dirname", lambda f, real=os.path.dirname: gone if dead(f) else real(f)), \
        patch.object(D.shutil, "disk_usage", lambda f: no(f) and usage(home)._replace(free=10**12)):
    plan, a = D.survey(there)
    assert not a["lack"] and a["where"] == 1 and all(not dead(f["folder"]) for f in a["files"]), a
    assert D.survey(there, where=0)[1]["lack"] > 0                                                                    # chosen by hand: says that there is no room

# a console that knows no umlauts
for script in ("installer.py",):
    out = subprocess.run([sys.executable, "-B", str(ROOT / script), "--comfyui", str(home / "Müller 空")], capture_output=True, env={**os.environ, "PYTHONIOENCODING": "ascii", "PYTHONUTF8": "0"})
    assert b"no ComfyUI in" in out.stdout and b"Traceback" not in out.stderr, out
print("windows paths: ok")
