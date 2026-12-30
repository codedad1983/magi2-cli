"""The ready blocks in subgraphs/ are built from the example workflows, so that they never fall behind.
python tests/test_blocks.py               do they still match?
python tests/test_blocks.py write         build them again, after a change in a workflow"""
import json, sys, uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HOME, MODEL = "MAGI2Home", "MAGI2_HOME_MODEL"
SAME = uuid.UUID("6d2f7c1e-2b0a-4c57-9f0b-2c5a7e1d9a42")             # the ids are the same after every build
PREVIEW = "$$canvas-image-preview"                                   # ComfyUI's name for the picture in a node


def workflow(name):
    return json.loads((ROOT / f"workflows/magi2_home_{name}.json").read_text("utf-8"))


class Block:
    """A workflow without its loose ends. nodes: by number. wires: [from, slot, to, input name]"""
    def __init__(self, name, title, says, words):
        flow = workflow(name)
        self.title, self.says, self.words, self.high = title, says, words, 440
        self.nodes = {x["id"]: x for x in flow["nodes"] if x["type"] != "MarkdownNote"}
        self.wires = [[l[1], l[2], l[3], self.nodes[l[3]]["inputs"][l[4]]["name"]] for l in flow["links"]]
        for x in self.nodes.values():
            x.pop("title", None)
            for y in x["inputs"]:
                y["link"] = None
        self.inputs, self.outputs = [], []

    def one(self, kind):
        return next(i for i, x in self.nodes.items() if x["type"] == kind)

    def drop(self, *kinds):
        gone = {i for i, x in self.nodes.items() if x["type"] in kinds}
        self.nodes = {i: x for i, x in self.nodes.items() if i not in gone}
        self.wires = [w for w in self.wires if w[0] not in gone and w[2] not in gone]

    def add(self, kind, pos, size, inputs, outputs, values, models=None):
        i = max(self.nodes) + 1
        self.nodes[i] = dict(id=i, type=kind, pos=pos, size=size, mode=0, inputs=[dict(name=n, type=t, link=None) for n, t in inputs], outputs=[dict(name=n, type=t, links=[]) for n, t in outputs],
                             properties={"Node name for S&R": kind, **({"models": models} if models else {})}, widgets_values=values)
        return i

    def wire(self, a, slot, b, name):
        self.wires = [w for w in self.wires if w[2:] != [b, name]] + [[a, slot, b, name]]

    def outside(self, name, kind, node, inner, value=None):
        """An input of the block, for this input of a node. value: what stands in its field; None: only a wire."""
        self.inputs.append((name, kind, node, inner, value))

    def give(self, name, kind, node, slot):
        self.outputs.append((name, kind, node, slot))

    def slot(self, node, name, kind):
        """The place of this input at its node. A field becomes an input."""
        some = self.nodes[node]["inputs"]
        if name not in [y["name"] for y in some]:
            some.append(dict(name=name, type=kind, widget={"name": name}, link=None))
        return [y["name"] for y in some].index(name)

    def build(self):
        me, links = str(uuid.uuid5(SAME, self.title)), []
        for x in self.nodes.values():
            for y in x["outputs"]:
                y["links"] = []

        def link(a, a_slot, b, b_slot, kind):
            links.append(dict(id=len(links) + 1, origin_id=a, origin_slot=a_slot, target_id=b, target_slot=b_slot, type=kind))
            if a > 0:
                self.nodes[a]["outputs"][a_slot]["links"].append(len(links))
            if b > 0:
                self.nodes[b]["inputs"][b_slot]["link"] = len(links)
            return len(links)

        for a, a_slot, b, name in self.wires:
            kind = self.nodes[a]["outputs"][a_slot]["type"]
            link(a, a_slot, b, self.slot(b, name, kind), kind)
        left, right = min(x["pos"][0] for x in self.nodes.values()), max(x["pos"][0] + x["size"][0] for x in self.nodes.values())
        ins, outs, given = [], [], []
        for k, (name, kind, node, inner, value) in enumerate(self.inputs):
            ins.append(dict(id=str(uuid.uuid5(SAME, f"{self.title} in {name}")), name=name, type=kind, linkIds=[link(-10, k, node, self.slot(node, inner, kind), kind)], pos=[left - 120, 130 + 20 * k]))
            given.append(dict(name=name, type=kind, link=None, **({} if value is None else {"widget": {"name": name}})))
        for k, (name, kind, node, a_slot) in enumerate(self.outputs):
            outs.append(dict(id=str(uuid.uuid5(SAME, f"{self.title} out {name}")), name=name, type=kind, linkIds=[link(node, a_slot, -20, k, kind)], pos=[right + 100, 130 + 20 * k]))
        inner = dict(id=me, version=1, state=dict(lastGroupId=0, lastNodeId=max(self.nodes), lastLinkId=len(links), lastRerouteId=0), revision=0, config={}, name=self.title,
                     inputNode=dict(id=-10, bounding=[left - 220, 110, 120, 40 + 20 * len(ins)]), outputNode=dict(id=-20, bounding=[right + 80, 110, 120, 40 + 20 * len(outs)]),
                     inputs=ins, outputs=outs, widgets=[], nodes=[{**x, "flags": {}, "order": k} for k, x in enumerate(self.nodes.values())], groups=[], links=links, extra={},
                     category="MAGI-2 Home", description=self.says)
        shown = [dict(name=PREVIEW, sourceNodeId=str(i), sourcePreviewName=PREVIEW) for i, x in self.nodes.items() if x["type"] == HOME + "KSampler"]
        outer = dict(id=1, type=me, pos=[100, 100], size=[460, self.high], flags={}, order=0, mode=0, inputs=given, outputs=[dict(name=n, type=t, links=[]) for n, t, *_ in self.outputs],
                     properties=dict(previewExposures=shown), widgets_values=[value for *_, value in self.inputs if value is not None], title=self.title)
        return dict(revision=0, last_node_id=1, last_link_id=0, nodes=[outer], links=[], version=.4, definitions=dict(subgraphs=[inner]), extra=dict(BlueprintDescription=self.says, BlueprintSearchAliases=self.words))


def clip(name, title, says, words, picture=False):
    s = Block(name, title, says, words)
    choice = next(x for x in workflow("quality")["nodes"] if x["type"] == HOME + "Quality")
    s.drop("SaveVideo", "PreviewAny", "LoadImage", HOME + "LoadLoRA")
    model, text, latent, sampler, vae, video = (s.one(k) for k in (HOME + "LoadModel", HOME + "TextEncode", HOME + "EmptyLatent", HOME + "KSampler", "VAELoader", "CreateVideo"))
    x, y = s.nodes[model]["pos"]
    steps = s.add(HOME + "Quality", [x + s.nodes[model]["size"][0] + 60, y], [360, 200], [("model", MODEL), ("vae", "VAE")], [("model", MODEL), ("steps", "INT")], choice["widgets_values"], choice["properties"].get("models"))
    start = s.nodes[sampler]["pos"][0]
    for i, n in s.nodes.items():                                     # room for it
        if i != steps and n["pos"][0] >= start:
            n["pos"][0] += max(0, x + s.nodes[model]["size"][0] + 480 - start)
    s.wire(model, 0, steps, "model"); s.wire(steps, 0, sampler, "model"); s.wire(steps, 1, sampler, "steps"); s.wire(vae, 0, steps, "vae")
    width, height, seconds = s.nodes[latent]["widgets_values"][:3]
    if picture:
        s.outside("picture", "IMAGE", latent, "first_frame")
    s.outside("prompt", "STRING", text, "prompt", s.nodes[text]["widgets_values"][1])
    s.outside("width", "INT", latent, "width", width)
    s.outside("height", "INT", latent, "height", height)
    s.outside("seconds", "FLOAT", latent, "seconds", seconds)
    s.outside("quality", "COMBO", steps, "quality", choice["widgets_values"][0])
    s.outside("seed", "INT", sampler, "seed", s.nodes[sampler]["widgets_values"][0])
    s.give("video", "VIDEO", video, 0)
    return s


def refine():
    s = Block("refiner", "MAGI-2 Refine", "Makes a finished video about twice as large, with twice the frames: 896 x 512 at 12.5 fps becomes 1920 x 1088 at 25 fps. Its sound stays.", ["upscale", "refiner", "enlarge", "25 fps"])
    s.drop("SaveVideo", "PreviewAny", *(HOME + k for k in ("LoadLoRA", "LoadModel", "EmptyLatent", "KSampler")))
    text, vae, big, back, video = (s.one(k) for k in (HOME + "TextEncode", "VAELoader", HOME + "Refiner", HOME + "Decode", "CreateVideo"))
    old = s.add(HOME + "EncodeClip", [60, 440], [400, 100], [("video", "VIDEO"), ("vae", "VAE")], [("samples", "MAGI2_SAMPLES")], [12.5, 0, 0])
    s.wire(vae, 0, old, "vae"); s.wire(old, 0, big, "samples")
    for i, pos in ((text, [60, 110]), (vae, [60, 610]), (big, [580, 110]), (back, [1020, 110]), (video, [1360, 110])):
        s.nodes[i]["pos"] = pos
    s.nodes[text]["widgets_values"][1] = ""
    s.outside("clip", "VIDEO", old, "video")
    s.outside("prompt", "STRING", text, "prompt", "")
    s.outside("size", "COMBO", big, "size", s.nodes[big]["widgets_values"][1])
    s.outside("seed", "INT", big, "seed", s.nodes[big]["widgets_values"][2])
    s.give("video", "VIDEO", video, 0)
    s.high = 260
    return s


def blocks():
    return [clip("lora_8_steps", "MAGI-2 Text to Video", "Makes a video with sound from your prompt.", ["t2v", "text to video", "video with sound"]),
            clip("first_frame", "MAGI-2 Picture to Video", "Makes a video with sound that starts with your picture.", ["i2v", "image to video", "first frame"], picture=True),
            refine()]


def whole(block):
    """Every wire is known at both ends, and every field outside has its value."""
    g, = block["definitions"]["subgraphs"]
    nodes, links = {x["id"]: x for x in g["nodes"]}, {l["id"]: l for l in g["links"]}
    for n, l in links.items():
        assert n in (nodes[l["origin_id"]]["outputs"][l["origin_slot"]]["links"] if l["origin_id"] > 0 else g["inputs"][l["origin_slot"]]["linkIds"]), l
        assert nodes[l["target_id"]]["inputs"][l["target_slot"]]["link"] == n if l["target_id"] > 0 else n in g["outputs"][l["target_slot"]]["linkIds"], l
    assert all(y["link"] is None or y["link"] in links for x in nodes.values() for y in x["inputs"])
    outer, = block["nodes"]
    assert outer["type"] == g["id"] and [y["name"] for y in outer["inputs"]] == [y["name"] for y in g["inputs"]] and len(outer["widgets_values"]) == sum("widget" in y for y in outer["inputs"])


if __name__ == "__main__":
    folder, wrong = ROOT / "subgraphs", []
    for s in blocks():
        block = s.build()
        whole(block)
        text, path = json.dumps(block, indent=1, ensure_ascii=False) + "\n", folder / f"{s.title}.json"
        if "write" in sys.argv[1:]:
            folder.mkdir(exist_ok=True)
            path.write_text(text, "utf-8")
        elif not path.exists() or path.read_text("utf-8") != text:
            wrong.append(f"{path.name} doesn't match the workflows. Run: python tests/test_blocks.py write")
    print("\n".join(wrong) or "all right")
    sys.exit(bool(wrong))
