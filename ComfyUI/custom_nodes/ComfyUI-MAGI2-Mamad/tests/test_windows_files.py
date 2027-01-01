"""Files that somebody else holds for a moment, Download right after Stop, a PC that would fall asleep: Windows, tried on any system. Needs neither torch nor a card. python tests/test_windows_files.py"""
import importlib, os, sys, tempfile, threading, time, types
from pathlib import Path
from unittest.mock import patch
ROOT = Path(__file__).resolve().parent.parent
sys.dont_write_bytecode = True
pack = types.ModuleType("magi2_pack"); pack.__path__ = [str(ROOT)]; sys.modules["magi2_pack"] = pack
S = importlib.import_module("magi2_pack.engine.system")
home, real, held = Path(tempfile.mkdtemp()), os.replace, [0]


def replace(a, b):
    held[0] += 1
    if held[0] % 4: raise PermissionError(13, "in use")
    return real(a, b)


with patch.object(os, "replace", replace), patch.object(S, "WINDOWS", True), patch.object(S.time, "sleep", lambda s: None):
    (home / "new").write_bytes(b"x"); S.replace(home / "new", home / "file")
    assert (home / "file").read_bytes() == b"x" and held[0] == 4
for name in ("latent_file", "kept_texts", "scenes"):
    assert "os.replace" not in (ROOT / "engine" / f"{name}.py").read_text("utf-8"), f"{name}.py: system.replace waits for a virus scanner"

# taking a file away never costs what was just made
gone = home / "held"; gone.write_text("x")
with patch.object(os, "remove", side_effect=PermissionError(13, "in use")), patch.object(S, "WINDOWS", True), patch.object(S.time, "sleep", lambda s: None): S.remove(gone)
S.remove(gone); S.remove(gone)
assert not gone.exists()

# weights in a deep folder
asked = []
with patch.object(S, "WINDOWS", True), patch.object(S, "_k", types.SimpleNamespace(CreateFileW=lambda path, *a: asked.append(path) or 5), create=True), patch.object(S.os.path, "abspath", lambda p: p):
    deep = "D:\\" + "\\".join(["long folder"] * 22) + "\\x.safetensors"
    assert S.open_direct(deep) == (5, True) and S.open_direct("D:\\x") == (5, True)
assert asked == ["\\\\?\\" + deep, "D:\\x"]

# Stop and at once Download again: the new download begins, and at its end it waits for a thread of the old one, which holds the file until its server answers
D = importlib.import_module("magi2_pack.engine.download")
ran = []


class Slow:
    """A download that needs a moment to stop."""
    def __init__(self, plan, broken=()):
        self.stop = threading.Event()
        self.thread = threading.Thread(target=lambda: (ran.append(self), self.stop.wait(5), time.sleep(.2)), daemon=True)


with patch.object(D, "Job", Slow), patch.object(D, "survey", lambda there, **k: ([], {"lack": 0})), patch.object(D, "survey_extra", lambda *a: ([], {"lack": 0})):
    for begin in (lambda: D.start({"broken": ()}), lambda: D.start_extra("refiner")):
        one = begin()
        assert begin() is one and one.thread.is_alive()
        one.stop.set()
        two = begin()
        assert two is not one and two.thread.is_alive() and not one.thread.is_alive()
        two.stop.set(); two.thread.join()
f = D.File("a.bin", "vae", 4, "0" * 64, ("a/b", "c"), "a.bin", "")
part, held[0] = D.Part(f, str(home), threading.Event()), 0
(home / "a.bin.part").write_bytes(b"1234")


def until_it_answers(a, b):
    held[0] += 1
    if held[0] < D.PATIENCE: raise PermissionError(13, "in use")
    return real(a, b)


with patch.object(os, "replace", until_it_answers), patch.object(S, "WINDOWS", True), patch.object(S.time, "sleep", lambda s: None): part._finish()
assert (home / "a.bin").read_bytes() == b"1234"

# a clip or a download of hours: the PC stays awake, the screen may go dark
said = []
with patch.object(S, "WINDOWS", True), patch.object(S, "_k", types.SimpleNamespace(SetThreadExecutionState=said.append), create=True):
    S.awake(True); S.awake(False)
assert said == [0x80000001, 0x80000000]
S.awake(True)                                                         # nothing on Linux
print("windows files: ok")
