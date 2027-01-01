"""The copy for the Comfy Registry: what .comfyignore leaves out is not needed by the rest. python tests/test_registry.py"""
import ast, importlib, re, shutil, subprocess, sys, tempfile, types
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
home = Path(tempfile.mkdtemp()).resolve(); copy = home / "comfyui-magi2-mamad"
g = lambda *a: subprocess.run(["git", "-C", str(copy), *a], check=True, stdout=subprocess.PIPE).stdout.decode()
shutil.copytree(ROOT, copy, ignore=shutil.ignore_patterns(".git", "__pycache__", "node.zip")); g("init", "-q"); g("add", "-A")
out = g("ls-files", "-z", "-ci", "--exclude-from=.comfyignore").split("\0")[:-1]
for f in out: (copy / f).unlink()
shutil.rmtree(copy / ".git")
assert {"installer.py", "install_windows.bat", "samples/moose.mp4", "tests/test_registry.py", "locales/update.py", "kernels/build_triton.py"} <= set(out), out
assert not [f for f in out if re.match(r"(engine|web|workflows|subgraphs|licenses)/|[a-z_]*nodes?\w*\.py$|LICENSE|NOTICE|README|pyproject|locales/.*json", f)], out
there = {p.relative_to(copy).as_posix() for p in copy.rglob("*") if p.is_file()}
print(f"{len(there)} files, {sum((copy / f).stat().st_size for f in there) / 1e6:.1f} MB, {len(out)} left out")

(copy / ".tracking").write_text("\n".join(sorted(there)))
pack = types.ModuleType("magi2_pack"); pack.__path__ = [str(copy)]; sys.modules["magi2_pack"] = pack
U = importlib.import_module("magi2_pack.engine.updates")
assert U.installer is None and U.managed() and U.obstacle(copy) == U.MANAGER
try: U.update(); assert False
except U.Problem as e: assert str(e) == U.MANAGER
(copy / ".tracking").unlink(); (copy / ".git").mkdir(); assert "installer.py" in U.obstacle(copy)

# what the registry's standards refuse: eval, exec, pip from the nodes, and several statements in one line
for f in sorted(there):
    if not f.endswith(".py"): continue
    code = (copy / f).read_text("utf-8"); tree = ast.parse(code)
    assert not [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ("eval", "exec")], f
    assert not re.search(r"[\"']pip[\"']", code), f
    for n in ast.walk(tree):
        for block in (getattr(n, k, None) for k in ("body", "orelse", "finalbody")):
            if isinstance(block, list): assert all(a.end_lineno < b.lineno for a, b in zip(block, block[1:])), (f, block[0].lineno)
shutil.rmtree(home, ignore_errors=True)
print("registry: ok")
