"""ComfyUI's simple view ("App"): every example names the inputs and results it shows there, and all of them exist. Needs no PyTorch. python tests/test_simple_view.py"""
import json
from pathlib import Path

FOLDER = Path(__file__).resolve().parent.parent / "workflows"
read = lambda path: json.loads(path.read_text("utf-8"))
SAVING = {"SaveVideo", "MAGI2HomeSaveScene", "MAGI2HomeSaveClip", "SaveImage", "PreviewImage"}
BOXES = {"magi2_scenes": {"MAGI2HomeScenes", "MAGI2HomeIdea"}, "magi2_prompts": {"MAGI2HomeTextEncodeSeveral"},          # made by the page (web/scenes.js, several_prompts.js, estimate.js), so they are not in what is sent
         "magi2_advisor": {"MAGI2HomeSampler", "MAGI2HomeKSampler", "MAGI2HomeKSamplerAdvanced", "MAGI2HomeRunTogether"}}
for file in sorted(FOLDER.glob("*.json")):
    flow, sent = read(file), read(FOLDER / "api" / f"{file.stem}_api.json")
    shown = flow["extra"].get("linearData")
    assert shown and shown["inputs"] and shown["outputs"], f"{file.name}: nothing to show in the simple view"
    nodes = {n["id"]: n for n in flow["nodes"]}
    for at, name, *more in shown["inputs"]:
        assert at in nodes and nodes[at].get("mode", 0) == 0, f"{file.name}: node {at} is not there or switched off"
        if nodes[at]["type"] in BOXES.get(name, ()):
            continue
        value = sent[str(at)]["inputs"].get(name)
        assert value is not None and not isinstance(value, list), f"{file.name}: {nodes[at]['type']} has no {name}, or a wire gives it"
        assert not more or set(more[0]) == {"height"}, (file.name, more)
    places = [tuple(row[:2]) for row in shown["inputs"]]
    assert len(set(places)) == len(places), f"{file.name}: an input stands there twice"
    for at in shown["outputs"]:
        assert at in nodes and nodes[at]["type"] in SAVING, f"{file.name}: {at} saves nothing"
print("the simple view of all examples: right")
