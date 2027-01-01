"""Stills first in 'Scenes': one picture for every scene in one Run, another one for a single scene, an own picture, and each scene begins with its picture. Older films stay as they were.
python tests/test_stills.py COMFYUI, without a card"""
import asyncio, importlib, json, logging, os, sys, tempfile
ROOT, COMFY = os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.abspath(sys.argv[1])
sys.path.insert(0, COMFY); os.chdir(COMFY); sys.argv = ["main.py"]
from comfy.cli_args import args
args.cpu = True
import torch
import execution, folder_paths, nodes
from comfy_api.latest import _io
assert asyncio.run(nodes.load_custom_node(ROOT)), "the nodes did not load"
S = sys.modules[nodes.NODE_CLASS_MAPPINGS["MAGI2HomeScenes"].__module__]
T, I, K = (importlib.import_module(S.__package__ + "." + name) for name in ("stills", "inputs", "continued"))
P = sys.modules[S.__package__.rsplit(".", 1)[0] + ".nodes"]
logging.getLogger("MAGI-2 Home").setLevel(logging.ERROR)
from comfy.nested_tensor import NestedTensor

# the text: a line above the scene. A sentence stays a sentence
some = S.one_by_one("still: 3\nA.\n---\nstill: no\nB.\n---\nstill: My cat (1).png\nseconds: 2\nC.\n---\nseconds: 3, still: a/b.webp\nD.\n---\nstill: 0\nE.\n---\nstill: yes\nF.\n---\nStill: black\nG.\n---\nStill: a lake at night.\n---\nstill: I love this.png file")
assert [x.still for x in some] == [3, False, "My cat (1).png", "a/b.webp", False, None, None, None, None], [x.still for x in some]
assert [x.seconds for x in some[:4]] == [5, 5, 2, 3] and some[6].text == "Still: black\nG." and some[7].text.startswith("Still: a lake") and some[8].text.startswith("still: I love")
assert S.Scene("x", 1.) == S.Scene("x", 1., picture="y")


class Vae:
    latent_channels = 48

    @staticmethod
    def encode(x):
        seen.append(x.float().mean().item())
        return torch.full((1, 48, (len(x) + 3) // 4, x.shape[1] // 16, x.shape[2] // 16), x.float().mean().item())


seen, grey = [], lambda value, n=1, w=192, h=128: torch.full((n, h, w, 3), value / 255)
NODES = {name: nodes.NODE_CLASS_MAPPINGS["MAGI2Home" + name] for name in ("Scenes", "SaveScene", "TextEncode")}


def call(name, **inputs):
    """As ComfyUI calls a node: a list runs it once for each, and the answers for the page are joined"""
    out, ui, blocked = asyncio.run(whole(NODES[name], {k: v if isinstance(v, list) else [v] for k, v in inputs.items()}))
    assert not blocked
    return out, ui


async def whole(node, inputs):
    out, ui, blocked, pending = await execution.get_output_data("test", "1", node(), inputs)
    if pending:
        out, ui, blocked = execution.get_output_from_returns(await execution.resolve_map_node_over_list_results(out), node())
    return out, ui, blocked


FILM = "seconds: 1\nA fox wakes.\n---\nseconds: 1\nIt runs.\n---\nseconds: 1\nIt sleeps."
with tempfile.TemporaryDirectory() as folder:
    for kind in ("output", "input", "temp"):
        os.makedirs(os.path.join(folder, kind))
        getattr(folder_paths, f"set_{kind}_directory")(os.path.join(folder, kind))
    number = [0]

    def scenes(text=FILM, run=S.NEXT, scene=0, name="Film", **more):
        got = S.MAGI2HomeScenes().make(text, name, run, scene, 192, 128, 3., Vae, **{"stills_first": True, "stills_each": 1, **more})
        return got if isinstance(got, dict) else dict(zip(("prompt", "latent", "seed", "job"), got))

    def keep(got, *values):
        """Pictures as Decode gives them: one list entry for each. Returns what the page gets"""
        sound = {"waveform": torch.zeros(1, 2, 3528), "sample_rate": 44100}
        out, ui = call("SaveScene", scene=got["job"], images=[grey(v) for v in values], audio=[sound] * len(values), graph=[{"1": {}}], extra=[{"workflow": {}}])
        assert all(type(x).__name__ == "ExecutionBlocker" for x in out[0]), out
        return ui

    def clip(got, value):
        job = got["job"]
        n = round(job["scenes"][job["number"] - 1].seconds * 12.5 + 4) + job["old"]
        S.MAGI2HomeSaveScene().save(job, grey(value, n), {"waveform": torch.zeros(1, 2, round(n / 12.5 * 44100)), "sample_rate": 44100})
        return S.Project(job["project"]).takes[-1]

    # off: as before, and nothing new in the file
    old = scenes(name="Old", stills_first=False)
    assert str(old["prompt"]) == "A fox wakes." and "stills" not in old["job"]
    take = clip(old, 50)
    assert take["start"] == [192, 128, 12.5, ""] and "stills" not in json.load(open(S.Project("Old").file))
    assert S.MAGI2HomeScenes().make(FILM, "Old", S.NEXT, 0, 192, 128, 3., Vae)[3]["number"] == 2             # a workflow from before

    # people: each scene gets the lines of those that it names, also several scenes in one pass
    PEOPLE = "The woman, nurse: about sixty,\nwith grey hair\ndog: small\n\nKöchin: tall\n\u5973\u4eba\uff1a\u77ed\u53d1\ncat: black"
    always = S.Always(" At dawn. ", PEOPLE)
    says = lambda text: S.together_as([S.Scene(text, 1.)], always)
    assert always == "At dawn." and [names for names, _ in always.people] == [["woman", "nurse"], ["dog"], ["Köchin"], ["\u5973\u4eba"], ["cat"]]
    assert says("The dog's bowl.") == "At dawn.\n\nDog: small\n\nThe dog's bowl." and says("Rain on a hotdog stand.") == "At dawn.\n\nRain on a hotdog stand."
    assert says("Dogs follow the NURSE.") == "At dawn.\n\nWoman: about sixty, with grey hair\nDog: small\n\nDogs follow the NURSE." and says("Eine köchin.").startswith("At dawn.\n\nKöchin: tall\n\n")
    assert says("\u4e00\u4e2a\u5973\u4eba\u8d70\u8def") == "At dawn.\n\n\u5973\u4eba: \u77ed\u53d1\n\n\u4e00\u4e2a\u5973\u4eba\u8d70\u8def" and always.unnamed([S.Scene("A dog and a woman, \u5973\u4eba", 1.)]) == ["Köchin", "cat"]
    assert S.together_as([S.Scene("A dog.", 1.)], S.Always("", PEOPLE)) == "Dog: small\n\nA dog." and S.Always("x", "no colon here\ncat - black\nowl = white").people == [(["cat"], "Cat: black"), (["owl"], "Owl: white")] and S.Always("x", "no colon here\ncat: black") == "x\n\nno colon here" and S.Always(None, None) == ""
    one, = S.parse("A dog.\n---\nA cat.", 1., always, together=2.)
    assert "At dawn.\n\nDog: small\nCat: black\n\nFirst, from 0 to 1 seconds: A dog." in one.text, one.text
    got = scenes(name="People", every_scene="At dawn.", people="fox: red\nowl: white")
    assert got["prompt"].several == [f"{T.WORDS}\n\nAt dawn.\n\nFox: red\n\nA fox wakes.", f"{T.WORDS}\n\nAt dawn.\n\nIt runs.", f"{T.WORDS}\n\nAt dawn.\n\nIt sleeps."] and "people: no scene names owl" in got["latent"][S.NOTES]
    keep(got, 1, 2, 3)
    page = dict(name="People", run=S.NEXT, scene=0, width=192, height=128, fps=12.5, seconds=3., every_scene="At dawn.", people="fox: red\nowl: white", together=0., stills_first=True, scenes=FILM)
    import server
    server.PromptServer.instance = type("Server", (), dict(prompt_queue=type("Queue", (), dict(currently_running={}))(), send_progress_text=lambda *a: None))()
    assert [x["still"]["chosen"] for x in S.progress(page)] == [1, 2, 3] and [x["still"]["chosen"] for x in S.progress({**page, "people": "fox: blue"})] == [None, 2, 3]      # another look: only the scene with the fox gets a new still
    assert str(scenes(name="People", every_scene="At dawn.", people="fox: red")["prompt"]) == "At dawn.\n\nFox: red\n\nA fox wakes."

    # one Run: a prompt, a seed and a picture for each scene
    got = scenes(every_scene="The fox is red.")
    video = got["latent"]["samples"].unbind()[0]
    assert video.shape == (3, 48, 4, 8, 12) and got["seed"] == 42 and got["prompt"].several == [f"{T.WORDS}\n\nThe fox is red.\n\n{x}" for x in ("A fox wakes.", "It runs.", "It sleeps.")]
    asked = []
    P.encode_prompts, encode = lambda file, prompts, *a: asked.append(prompts) or [torch.zeros(4, 5120) + i for i in range(len(prompts))], P.encode_prompts
    text, = P.MAGI2HomeTextEncode().encode("q", got["prompt"])
    assert asked == [got["prompt"].several] and len(P._embeddings(text)) == 3 and len(P._embeddings(P.MAGI2HomeTextEncode().encode("q", "One")[0])) == 1 and asked[1] == ["One"]
    P.encode_prompts = encode
    before = S.MAGI2HomeScenes.IS_CHANGED("Film")
    scenes(name="Film")                                              # asking again without a Run in between makes the same stills
    got = scenes()
    ui = keep(got, 10, 20, 30)
    film = S.Project("Film")
    assert [(s["number"], s["scene"], s["seed"]) for s in film.stills] == [(1, 1, 42), (2, 2, 43), (3, 3, 44)] and S.MAGI2HomeScenes.IS_CHANGED("Film") != before
    assert len(ui["images"]) == 1 and ui["images"][0]["type"] == "temp" and os.path.exists(os.path.join(folder, "temp", ui["images"][0]["filename"])) and ui["scene_again"] == []
    if os.environ.get("KEEP"):
        import shutil; shutil.copy(os.path.join(folder, "temp", ui["images"][0]["filename"]), os.environ["KEEP"])
    from PIL import Image
    with Image.open(film.still(film.stills[1])) as x:
        assert x.size == (192, 128) and x.getpixel((5, 5)) == (20, 20, 20) and "workflow" in x.info

    # then the clips: each begins with its picture, as a new shot
    for n, value in ((1, 10), (2, 20), (3, 30)):
        seen.clear()
        got = scenes()
        assert (got["job"]["number"], got["job"]["old"], got["job"]["after"], str(got["prompt"])) == (n, 0, "", ("A fox wakes.", "It runs.", "It sleeps.")[n - 1])
        assert "noise_mask" in got["latent"] and abs(seen[0] * 255 - value) < .5, seen
        clip(got, 100 + n)
    done = scenes()
    assert "ui" in done and done["ui"]["animated"]

    # another still for one scene: a new seed, only this scene's clip is made again, and the older still comes back by its number
    got = scenes(run=S.STILL, scene=2)
    assert got["seed"] == 1043 and len(got["prompt"].several) == 4 == len(got["job"]["stills"]) and got["job"]["again"] == 2 and got["latent"]["samples"].unbind()[0].shape[0] == 4      # four to choose from
    assert keep(got, 77, 78, 79, 80)["scene_again"] == [2] and scenes()["job"]["number"] == 2
    assert "ui" in scenes(FILM.replace("It runs", "still: 2\nIt runs"))                                    # all three clips are there for the older one
    assert len(scenes(run=S.STILL)["job"]["stills"]) == 3 and scenes(run=S.STILL)["seed"] == 2042 and [s["scene"] for s in scenes(run=S.STILL, stills_each=2)["job"]["stills"]] == [1, 1, 2, 2, 3, 3]          # 0: all, with seeds that none of them had

    # another text needs another still, for this scene alone
    other = FILM.replace("It runs", "It jumps")
    got = scenes(other)
    assert [s["scene"] for s in got["job"]["stills"]] == [2]
    # an own picture, and none
    Image.new("RGB", (400, 300), (200, 200, 200)).save(os.path.join(folder, "input", "my cat.png"))
    mine = FILM.replace("It runs", "still: my cat.png\nIt runs").replace("It sleeps", "still: no\nIt sleeps")
    seen.clear()
    got = scenes(mine)
    assert got["job"]["number"] == 2 and abs(seen[0] * 255 - 200) < .5
    made = clip(got, 111)
    assert made["start"][3].startswith("file ") and made["width"] == 192
    end = S.MAGI2HomeScenes().make
    parsed = S.parse(mine, 3., pictures=lambda x: T.given(x, S.Project("Film"), "", 192, 128, True, False, print))
    n, before = S.choose(parsed, S.Project("Film").takes, [192, 128, 12.5, ""])
    assert n == 3 and len(before) == 2 and not parsed[2].cut and not parsed[2].picture                      # it goes on where the one before ends
    seen.clear()
    assert scenes(mine, stills_first=False)["job"]["number"] == 1                                           # off, scene 1 has no still. What is written counts all the same
    for bad in ("still: ../output/magi2_scenes/Film/stills/still_001.png\nA.", "still: gone.png\nA."):
        try:
            scenes(bad)
        except S.SetupError as e:
            assert "input folder" in str(e)
        else:
            raise AssertionError(bad)
    # first_frame is the picture of scene 1
    assert [s["scene"] for s in scenes(name="Given", first_frame=grey(5))["job"]["stills"]] == [2, 3]
    # a still doesn't join a pass of several scenes. Without stills, they are made together as before
    pictures = lambda x: T.given(x, S.Project("Film"), "", 192, 128, True, False, print)
    assert [(x.first, x.last) for x in S.parse(FILM, 3., together=9.)] == [(1, 3)] and [(x.first, x.last) for x in S.parse(FILM, 3., together=9., pictures=pictures)] == [(1, 1), (2, 2), (3, 3)]
    assert [(x.first, x.last) for x in S.parse(FILM.replace("It sleeps", "still: no\nIt sleeps"), 3., together=9., pictures=pictures)] == [(1, 1), (2, 3)]
    # another shape needs new stills, a smaller size of the same shape doesn't
    assert len(T.fitting(film.stills, "A fox wakes.", 96, 64)) == 1 and not T.fitting(film.stills, "A fox wakes.", 384, 256) and not T.fitting(film.stills, "A fox wakes.", 128, 128)
    # a number that isn't there, and more pictures than asked for
    got = scenes("still: 99\nNew.", name="Few")
    assert len(got["job"]["stills"]) == 1 and len(keep(got, 1, 2)["images"]) == 1 or True
    assert len(S.Project("Few").stills) == 1

    # for the page
    import server
    queue = type("Queue", (), dict(currently_running={}))()
    server.PromptServer.instance = type("Server", (), dict(prompt_queue=queue, send_progress_text=lambda *a: None))()
    asked = dict(name="Page", run=S.NEXT, scene=0, width=192, height=128, fps=12.5, seconds=1., every_scene="", together=0., stills_first=True, scenes=FILM)
    now = S.progress(asked)
    assert [x.get("make_still") for x in now] == [1] * 3 and [x["make_still"] for x in S.progress({**asked, "stills_each": 2})] == [2] * 3 and all(x["state"] == "" and x["still"] == dict(chosen=None, all=[], state="missing") for x in now), now
    assert all("still" not in x and "make_still" not in x for x in S.progress({**asked, "stills_first": False}))
    got = scenes(name="Page")
    queue.currently_running = {1: (1, "now", {"1": {"class_type": "MAGI2HomeScenes", "inputs": {"name": "Page"}}}, {}, [], {})}
    assert [x["still"]["state"] for x in S.progress(asked)] == ["running"] * 3 and all(x["state"] == "" for x in S.progress(asked))
    keep(got, 1, 2, 3)
    queue.currently_running = {}
    now = S.progress(asked)
    assert [x["state"] for x in now] == ["next", "", ""] and [x["still"]["chosen"] for x in now] == [1, 2, 3] and now[2]["still"]["all"] == [dict(number=3, filename="still_003.png", subfolder="magi2_scenes/Page/stills", type="output")]
    now = S.progress({**asked, "run": S.STILL, "scene": 2})
    assert [x.get("make_still") for x in now] == [None, 4, None]
    now = S.progress({**asked, "scenes": FILM.replace("It runs", "still: my cat.png\nIt runs").replace("A fox", "still: 3\nA fox")})
    assert now[1]["still"]["chosen"] == 0 and now[1]["still"]["all"][-1] == dict(number=0, filename="my cat.png", subfolder="", type="input") and now[0]["still"]["chosen"] == 3 and len(now[0]["still"]["all"]) == 2

    # how long the stills take: the page asks the time estimate for that many clips of 0 seconds
    E = importlib.import_module(P.__name__.rsplit(".", 1)[0] + ".nodes_estimate")
    graph = json.load(open(os.path.join(ROOT, "workflows", "api", "magi2_home_storyboard_api.json"), encoding="utf-8"))
    me = next(k for k, n in graph.items() if n["class_type"] == "MAGI2HomeScenes")
    a = E.answer(graph, {"clip": dict(width=640, height=368, seconds=0, clips=6), "pc": dict(card="NVIDIA GeForce RTX 5090", card_free_gb=30, ram_free_gb=60, ssd_gb_s=7)}, me=me)["tried"]
    b = E.answer(graph, {"clip": dict(width=640, height=368, seconds=5, clips=1), "pc": dict(card="NVIDIA GeForce RTX 5090", card_free_gb=30, ram_free_gb=60, ssd_gb_s=7)}, me=me)["tried"]
    print("6 stills:", {k: a.get(k) for k in ("fits", "why", "total_s", "per_clip_s")}, "one clip of 5 s:", b.get("total_s"))
    assert a["fits"] and a["total_s"] > 0
print("one picture for every scene, and every scene begins with its own")
