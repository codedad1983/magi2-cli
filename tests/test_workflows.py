"""The note in every example workflow names the version it needs, and the workflow uses nothing newer. tests/inputs.json says which version brought which node, input and choice.

python tests/test_workflows.py                    workflows against the list
python tests/test_workflows.py COMFYUI            and the list against the nodes, loaded by the ComfyUI in this folder
python tests/test_workflows.py COMFYUI 2.7.0      after a change: adds what is new to the list, as new in 2.7.0, and writes the needed version into the notes"""
import json, re, sys
from pathlib import Path

ROOT, OURS = Path(__file__).resolve().parent.parent, "MAGI2Home"
LIST = Path(__file__).with_name("inputs.json")
NOTE = re.compile(r"Needs version (\d+\.\d+\.\d+) of these nodes")
COMFYUIS = "sampler_name", "scheduler"                                # their choices are ComfyUI's
number = lambda version: tuple(map(int, version.split(".")))


def from_comfyui(folder):
    """Node -> its inputs and choices, as "name" and "name=choice", from the real ComfyUI. Names of files are left out: they depend on the PC."""
    import asyncio, logging, os, tempfile
    base = Path(tempfile.mkdtemp())
    for name in ("custom_nodes", "input", "output", "temp", "user", "models"):
        (base / name).mkdir()
    (base / "custom_nodes/ComfyUI-MAGI2-Mamad").symlink_to(ROOT)
    os.chdir(folder); sys.path[0] = folder; sys.argv = ["main.py", "--cpu", "--base-directory", str(base), "--disable-auto-launch"]
    import comfy.options; comfy.options.enable_args_parsing()
    loop = asyncio.new_event_loop(); asyncio.set_event_loop(loop)
    import nodes, server
    from app.assets.manager import default_asset_manager
    server.PromptServer(loop, default_asset_manager()); logging.disable(logging.CRITICAL)
    loop.run_until_complete(nodes.init_extra_nodes(init_custom_nodes=True, init_api_nodes=False))
    result = {}
    for node, c in nodes.NODE_CLASS_MAPPINGS.items():
        if node.startswith(OURS):
            result[node] = names = []
            for part in ("required", "optional"):
                for name, (kind, *more) in (c.INPUT_TYPES().get(part) or {}).items():
                    choices = kind if isinstance(kind, (list, tuple)) else more[0].get("options", ()) if kind == "COMBO" else ()
                    names += [name, *(f"{name}={x}" for x in choices if name not in COMFYUIS and not re.search(r"\.[a-z]\w+$", str(x)))]
    assert len(result) > 15, f"only {len(result)} nodes were loaded"
    return result


def flows():
    """name, path and content of the workflow, content of its version for the API"""
    paths = sorted((ROOT / "workflows").glob("*.json"))
    assert [p.stem + "_api" for p in paths] == sorted(p.stem for p in (ROOT / "workflows/api").glob("*.json")), "a workflow is missing in workflows or in workflows/api"
    return [(p.stem, p, *(json.loads(q.read_text("utf-8")) for q in (p, p.parent / f"api/{p.stem}_api.json"))) for p in paths]


def needed(api, since):
    """The version that this workflow needs, and what in it is that new"""
    uses = {}
    for x in api.values():
        node = x["class_type"]
        if node.startswith(OURS):
            assert node in since, f"{node} is not in inputs.json"
            for name, value in x["inputs"].items():
                name = name.split(".")[0]                            # prompts.prompt_1 belongs to the input that grows, prompts
                assert name in since[node], f"{node} has no input {name}"
                for what in (name, f"{name}={value}"):
                    uses.setdefault(max(since[node][""], since[node].get(what, "0.0.0"), key=number), set()).add(f"{node}.{what}")
    newest = max(uses, key=number)
    return newest, sorted(uses[newest])


def read_list():
    """node -> input or choice -> version. "" is the node itself."""
    return {node: {"": min(versions, key=number), **{x: v for v, some in versions.items() for x in some}} for node, versions in json.loads(LIST.read_text("utf-8")).items()}


def twins(flow, api):
    """Where the version for the API has another node or wire than the workflow, and a Create Video whose fps can differ from the clip's without a note"""
    nodes, links, wrong = {x["id"]: x for x in flow["nodes"]}, {l[0]: l for l in flow["links"]}, []
    for i, x in nodes.items():
        if x["type"] in ("MarkdownNote", "Reroute") or x["mode"]:
            continue
        twin = api.get(str(i), {"class_type": "nothing", "inputs": {}})
        if twin["class_type"] != x["type"]:
            wrong.append(f"node {i} is {x['type']}, in workflows/api {twin['class_type']}")
            continue
        for y in x["inputs"]:
            l, there = links.get(y["link"]), twin["inputs"].get(y["name"])
            while l and nodes[l[1]]["type"] == "Reroute":
                l = links.get(nodes[l[1]]["inputs"][0]["link"])
            here = [str(l[1]), l[2]] if l and not nodes[l[1]]["mode"] else None
            if here != (there if isinstance(there, list) else None):
                wrong.append(f"{x['type']}.{y['name']} comes from {here}, in workflows/api from {there}")
        if x["type"] == "CreateVideo" and not isinstance(twin["inputs"]["fps"], list) and not any(n["type"] == "MarkdownNote" and n.get("title") == "fps" for n in nodes.values()):
            wrong.append("fps of Create Video is not connected, and no note beside it says so")
    return wrong


LATER = {}                                                            # an example whose note speaks of buttons that came later than its nodes: name -> version
SAVED = {"MAGI2HomeContinue": 14, "MAGI2HomeScenes": 17, "MAGI2HomeDecode": 5}          # values of the nodes in web/continued.js when they are saved today


def old_ways():
    """Examples and blueprints with a node that was saved without its newest settings. web/continued.js gives it the old ones, so who starts from it would never get the new way."""
    for path in sorted((*(ROOT / "workflows").glob("*.json"), *(ROOT / "subgraphs").glob("*.json"))):
        flow = json.loads(path.read_text("utf-8"))
        for x in (x for graph in (flow, *flow.get("definitions", {}).get("subgraphs", [])) for x in graph["nodes"]):
            if len(x.get("widgets_values") or ()) < SAVED.get(x["type"], 0):
                yield f"{path.name}: {x['type']} has {len(x['widgets_values'])} of {SAVED[x['type']]} values and gets the old way"


def check(real=None):
    since, wrong = read_list(), [*old_ways()]
    for node, names in (real or {}).items():
        new = [x for x in names if x not in since.get(node, {})]
        wrong += [f"{node}: {', '.join(new)} not in tests/inputs.json. Run this test with ComfyUI's folder and the number of the next version"] if new else []
    for name, _, flow, api in flows():
        if any("widgets_values_named" in x for x in flow["nodes"]):
            wrong.append(f"{name}: has widgets_values_named, a second copy of the values that ComfyUI believes first and nobody keeps up to date")
        notes = [str(x["widgets_values"][0]) for x in flow["nodes"] if x["type"] == "MarkdownNote"]
        says, (version, why) = [v for text in notes for v in NOTE.findall(text)], needed(api, since)
        ours = lambda some: sorted((str(i), kind) for i, kind in some if kind.startswith(OURS))
        if says != [LATER.get(name, version)]:
            wrong.append(f"{name}: needs {version} because of {', '.join(why)[:200]}, its note says {' and '.join(says) or 'nothing'}")
        wrong += [f"{name}: {x}" for x in twins(flow, api)]
        if not set(ours((i, x["class_type"]) for i, x in api.items())) <= set(ours((x["id"], x["type"]) for x in flow["nodes"])):
            wrong.append(f"{name}: other nodes than in workflows/api")
    return wrong


def write(real, version):
    known = json.loads(LIST.read_text("utf-8")) if LIST.exists() else {}
    for node, names in real.items():
        old = {x for some in known.get(node, {}).values() for x in some}
        new = [x for x in names if x not in old]
        if new:
            known.setdefault(node, {}).setdefault(version, []).extend(new)
            print("new:", node, ", ".join(new))
    row = lambda versions: "{" + ",\n  ".join(f"{json.dumps(v)}: {json.dumps(some)}" for v, some in versions.items()) + "}"
    LIST.write_text("{\n" + ",\n".join(f" {json.dumps(node)}: {row(versions)}" for node, versions in known.items()) + "\n}\n", "utf-8")
    since = read_list()
    for name, path, flow, api in flows():
        for x in flow["nodes"]:
            if x["type"] == "MarkdownNote" and NOTE.search(x["widgets_values"][0]):
                text = NOTE.sub(f"Needs version {needed(api, since)[0]} of these nodes", x["widgets_values"][0])
                if text != x["widgets_values"][0]:
                    x["widgets_values"][0] = text
                    path.write_text(json.dumps(flow, indent=1, ensure_ascii=False), "utf-8")
                    print("Another version, so say in its note what is new:", name)


if __name__ == "__main__":
    folder, version = [*sys.argv[1:], None, None][:2]                 # ComfyUI gets arguments of its own
    real = from_comfyui(str(Path(folder).resolve())) if folder else None
    if version:
        write(real, version)
    wrong = check(real)
    print("\n".join(wrong) or "all right")
    sys.exit(bool(wrong))
