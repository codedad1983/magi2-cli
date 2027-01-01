"""The line about an old ComfyUI. Needs neither torch nor a card. python tests/test_versions.py"""
import re, sys, types
from pathlib import Path
from unittest.mock import patch
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine")); sys.dont_write_bytecode = True
import versions as V

for version in ("0.3.75", "0.9.1", "0.49.3", "v0.49.0"): assert version in V.old(version) and "0.50 or newer" in V.old(version)
for version in ("0.50.0", "0.50", "0.51.2", "0.100.0", "1.0.0", "unknown", "", None): assert V.old(version) is None, version
with patch.dict(sys.modules, comfyui_version=types.SimpleNamespace(__version__="0.42.1")): assert "0.42.1" in V.notice()
with patch.dict(sys.modules, comfyui_version=types.SimpleNamespace(__version__="0.50.0")): assert V.notice() is None
with patch.dict(sys.modules, comfyui_version=None): assert V.notice().startswith("This ComfyUI is very old. ")
assert re.search(rf"ComfyUI\S* {re.escape(V.COMFYUI)} or newer", (ROOT / "README.md").read_text("utf-8"))
assert re.search(r'requires-comfyui = ">=([\d.]+)"', (ROOT / "pyproject.toml").read_text("utf-8"))[1].startswith(V.COMFYUI)
start = (ROOT / "__init__.py").read_text("utf-8")
assert start.index("notice()") < start.index("from . import attention_node"), "before the first node, which may be what fails"
print("versions: ok")
