"""The low-end models get their experts from another reader: it must accept everything it is called with."""

import ast
import inspect
from pathlib import Path

from backend import w4a8_ops
from backend import progressive_experts


def test_the_reader_accepts_the_call():
    tree = ast.parse(Path(w4a8_ops.__file__).read_text(encoding="utf-8"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "run_layer_experts"]
    readers = [c for c in vars(progressive_experts).values() if inspect.isclass(c) and "run_layer_experts" in vars(c)]
    assert calls and readers
    for call in calls:
        given = {k.arg for k in call.keywords if k.arg}
        for reader in readers:
            assert given <= set(inspect.signature(reader.run_layer_experts).parameters)
