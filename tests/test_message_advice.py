"""Every message that stops a clip says what to do: python3 tests/test_message_advice.py. Without PyTorch."""
import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OURS = {"SetupError", "RefinerError", "IdeaError", "TextError", "BadReference", "LoraError"}
DO = re.compile(r"\b(choose|connect|set|press|write|download|raise|lower|close|use|make|undo|update|install|restart|start|load|encode|try|wait|delete|bypass|type|copy|report|run|known are|one of|from \{|a number|auto, |multiples|with drop)\b", re.I)
KNOWN = {"There is no folder {}.", "There are no videos in {}.", "Scene {} has no prompt.",      # beside the node that names it: nothing to add
         "Generation {}: {}", "{}: {}", "Clip {} can't be read: {}", "Scene {}: '{}: {}' is too small. {}.", "The card ran out of memory in step {}. {}{}{}",        # the advice is in the last value
         "Generations {} and {} differ in the model file."}                    # never seen by a user: these run one group after the other


# ComfyUI's page looks for these words in every error and puts its own headline above ours, whatever stands behind them (frontend 1.62.3). With "CUDA error", people update a driver that has no fault.
THEIRS = re.compile(r"\bCUDA error\b|\bHIP error\b|\b(cuda|hip)Error\w+|\bdevice-side assert|\bAcceleratorError\b|\bno kernel image is available\b|\bno space left on device\b|\bnot enough space on the disk\b"
                    r"|\[Errno 2(8)?\]|^[\w .-]{1,40} model not found\.?\s*$|\b(cannot be|not) broadcast|\bmust match the size of tensor\b|\bis invalid for input of size\b|\bconnection (refused|reset|aborted)\b|\bbatch complete\b|\bfailed safety check\b", re.I)


def text(node):
    """The words of a message, {} for each value. None if it isn't written there."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return "".join(v.value if isinstance(v, ast.Constant) else "{}" for v in node.values)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        a, b = text(node.left), text(node.right)
        return None if a is None and b is None else (a or "{}") + (b or "{}")
    return None


def silent():
    for path in sorted((*ROOT.glob("*.py"), *(ROOT / "engine").glob("*.py"))):
        for node in ast.walk(ast.parse(path.read_text("utf-8"))):
            if isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call) and node.exc.args:
                name = node.exc.func.attr if isinstance(node.exc.func, ast.Attribute) else getattr(node.exc.func, "id", "")
                says = text(node.exc.args[0])
                if name in OURS and says and says not in KNOWN and "{}" != says and not DO.search(says):
                    yield f"{path.relative_to(ROOT)}:{node.lineno}: {says}"


def misread():
    for path in sorted((*ROOT.glob("*.py"), *(ROOT / "engine").glob("*.py"))):
        for node in ast.walk(ast.parse(path.read_text("utf-8"))):
            for part in ast.walk(node) if isinstance(node, (ast.Raise, ast.Return)) else ():
                says = text(part)
                if says and THEIRS.search(says):
                    yield f"{path.relative_to(ROOT)}:{part.lineno}: ComfyUI would name another cause: {says}"


if __name__ == "__main__":
    wrong = list(dict.fromkeys([*silent(), *misread()]))
    print("\n".join(wrong) or "all right")
    sys.exit(bool(wrong))
