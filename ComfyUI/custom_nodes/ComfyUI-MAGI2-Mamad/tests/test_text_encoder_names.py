"""A workflow names its text encoder as the other system writes folders, or names one that isn't installed. python tests/test_text_encoder_names.py COMFYUI, without a card."""
import os, sys, tempfile
ROOT, COMFY = os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.abspath(sys.argv[1])
sys.path[:0] = [COMFY]; os.chdir(COMFY); sys.argv = ["main.py"]
from comfy.cli_args import args
args.cpu = True
import folder_paths, importlib, importlib.util
spec = importlib.util.spec_from_file_location("ours", ROOT + "/__init__.py", submodule_search_locations=[ROOT]); ours = importlib.util.module_from_spec(spec); sys.modules["ours"] = ours
ours.__path__ = [ROOT]; N = importlib.import_module("ours.nodes")                                   # the module alone, without the pages of the pack

home = tempfile.mkdtemp(); os.makedirs(home + "/sub")
FILE = "qwen3.5_27b_w4a8_int.safetensors"
open(f"{home}/sub/{FILE}", "wb").write(b"x")
folder_paths.folder_names_and_paths["text_encoders"] = ([home], {".safetensors"}); folder_paths.filename_list_cache.clear()
N._more_texts = lambda: {}
right = f"{home}/sub/{FILE}"
for name in (f"sub/{FILE}", f"sub\\{FILE}"):
    assert N._text_instead(name) is None and os.path.samefile(N._text_path(name), right), name
assert N._text_path("other/there_is_none.safetensors") is None
for name in (FILE, f"elsewhere\\{FILE}", "qwen3.5_27b_fp8.safetensors"):                               # the same file in another folder, and another file
    assert N._text_instead(name) == f"sub/{FILE}", name
print("all ok")
