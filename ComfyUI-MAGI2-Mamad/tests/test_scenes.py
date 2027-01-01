"""Several scenes: how the text is read, which scene comes next, takes and outdated scenes, and the files: every picture once, the sound without a click, the pictures not coded twice.
python tests/test_scenes.py COMFYUI, without a card"""
import asyncio, importlib, json, logging, math, os, sys, tempfile
ROOT, COMFY = os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.abspath(sys.argv[1])
sys.path.insert(0, COMFY); os.chdir(COMFY); sys.argv = ["main.py"]
from comfy.cli_args import args
args.cpu = True
import torch
import folder_paths, nodes
assert asyncio.run(nodes.load_custom_node(ROOT)), "the nodes did not load"
S = sys.modules[nodes.NODE_CLASS_MAPPINGS["MAGI2HomeScenes"].__module__]
K, V, F, I = (importlib.import_module(S.__package__ + "." + name) for name in ("continued", "ear_vae", "frames", "inputs"))
P = sys.modules[S.__package__.rsplit(".", 1)[0] + ".nodes"]
K._part = P._part = lambda name, what: name
logging.getLogger("MAGI-2 Home").setLevel(logging.ERROR)
from comfy.nested_tensor import NestedTensor


def refused(what, *words):
    try:
        what()
    except S.SetupError as e:
        assert all(w in str(e) for w in words), e
        return
    raise AssertionError(("not refused", words))


# the text
a, b, c = S.parse("seconds: 3\nseed: 7\n\nA fox wakes.\nIt yawns.\n---\nIt runs.\r\n -----\t\nseconds: 2.5s, cut: yes\nNight: a train.\n---\n\n", 5)
assert (a.text, a.seconds, a.seed, a.cut) == ("A fox wakes.\nIt yawns.", 3., 7, False) and b == S.Scene("It runs.", 5.) and (c.text, c.seconds, c.cut) == ("Night: a train.", 2.5, True)
one, = S.parse("memory: 4 overlap: 1 take: 2\nHello -- there --- friend", 5, "Anna wears red.")
assert (one.text, one.memory, one.overlap, one.take) == ("Anna wears red.\n\nHello -- there --- friend", 4., 1., 2)
one, = S.parse("memory: Sound\nHello"); assert (one.memory, one.remembers(5.), one.remembers(0.), one.remembers(8.)) == (S.SOUND, 5., 5., 8.)      # it hears the seconds before it, but doesn't see them
assert (one.sees(.5), one.sees(.3)) == (S.UNSEEN, S.UNSEEN) and [S.parse(t + "Hello")[0].sees(x) for t in ("", "memory: 0\n", "memory: 5\n") for x in (S.UNSEEN, .3)] == [S.UNSEEN, .3, S.UNSEEN, .3, .5, .3]      # 'memory: 5' above a scene also sees them where the node only hears
assert S.parse("ending: yes\nBye.")[0] == S.Scene("Bye.", 5., ending=True) and S.parse("Ending: happy")[0].text == "Ending: happy" and [x.ending for x in S.parse("A.\n---\nB.\n---\nending: yes\nC.", 2, "", 4)] == [False, True]
assert S.parse("Cut: the camera falls.")[0].text == "Cut: the camera falls." and S.parse("cut: black")[0].text == "cut: black" and S.parse("Take: one apple a day.")[0].text == "Take: one apple a day."
refused(lambda: S.parse(" \n---\n"), "at least one scene"), refused(lambda: S.parse("A.\n---\nseconds: x\nB."), "Scene 2", "seconds"), refused(lambda: S.parse("seconds: 0\nA."), "too small"), refused(lambda: S.parse("A.\n---\nseed: 3"), "Scene 2", "no prompt")

# people: also as a line that says whom a reference shows, in the forms that people write
for line, names in {"ref_1 Named [Bruno]: real face and body": ["Bruno", "ref_1"], "ref_2: [Anna], close-up": ["Anna", "ref_2"], "ref_3 (the dog): small": ["dog", "ref_3"], "ref_4 is Kofi: tall": ["Kofi", "ref_4"], "@ref1 and @ref2 show Mei: her face": ["Mei", "@ref1", "@ref2"],
                    "ref_5: the kitchen, without people": ["ref_5"], "Nameda: tall": ["Nameda"], "the woman, nurse: about sixty": ["woman", "nurse"]}.items():
    (found, said), = S.Always("", line).people
    assert found == names and (said == line or "ref" not in line), (line, found, said)
two = S.Always("Soft light.", "ref_1 Named [Anna]: her face\nref_2 Named [Anna]: her whole body\nref_3 Named [Bruno]: a man\nref_4: the kitchen. Keep the room\ndog: small")
film = S.one_by_one("Anna walks in.\n---\ncut: yes\nBruno waves at Anna.\n---\nThe room is empty.")
assert two.unnamed(film) == ["dog"] and [[names[0] for names, _ in S.who([x], two.of(film))] for x in film] == [["Anna", "Anna"], ["Anna", "Anna", "Bruno"], []]
first, second, third = (x.text for x in S.grouped(film, two.of(film), 0, [], [640, 368, 12.5, ""]))
assert first == "Soft light.\n\nref_4: the kitchen. Keep the room\n\nref_1 Named [Anna]: her face\nref_2 Named [Anna]: her whole body\n\nAnna walks in." and "ref_3 Named [Bruno]: a man" in second and "ref_1" not in third and "ref_4: the kitchen" in third       # what no scene names stands before all of them
assert "dog" not in first + second + third and str(S.Always("A.", "dog: small").of(film)) == "A."                                               # somebody without a reference stays out, as before
assert S.before(film[:1], S.Always("A.", "Anna: tall")) == S.before(film[:1], S.Always("A.", "Anna: tall").of(film)) == "A.\n\nAnna: tall"         # the same words as before: finished scenes stay finished

# which one comes next
START, takes = [640, 368, 12.5, ""], []


def made(scenes, n, before, seed=1):
    s = scenes[n - 1]
    takes.append(dict(id=f"t{len(takes)}", scene=s.first, last=s.last, take=1 + sum(t["scene"] == s.first for t in takes), text=s.text, seconds=s.seconds, seed=seed, asked=s.seed, after=before[-1]["id"] if before and not s.cut else "", start=START))


def go(text, run=S.NEXT, scene=0, start=START, together=0):
    scenes = S.parse(text, together=together, takes=takes, start=start)
    n, before = S.choose(scenes, takes, start, run, scene)
    if n:
        made(scenes, n, before, S.seed_of(scenes[n - 1], takes, 42, before[-1]["id"] if before else ""))
    return n, [t["id"] for t in before], takes[-1]["seed"]


T = "One.\n---\nTwo.\n---\nThree."
assert [go(T) for _ in range(3)] == [(1, [], 42), (2, ["t0"], 43), (3, ["t0", "t1"], 44)] and go(T)[:2] == (None, ["t0", "t1", "t2"])
assert go(T, S.AGAIN) == (3, ["t0", "t1"], 1044) and go(T)[:2] == (None, ["t0", "t1", "t3"])                      # the last one again: the new take counts
assert go(T, S.AGAIN, 2) == (2, ["t0"], 1043)
scenes = S.parse(T)
assert S.outdated(scenes, takes, S.chosen(scenes, takes, START)) == [3] and go(T) == (3, ["t0", "t4"], 44) and go(T)[0] is None
old = T.replace("Two.", "take: 1\nTwo.")                             # the first take again, and with it the scene made after it
assert S.choose(S.parse(old), takes, START) == (None, [takes[i] for i in (0, 1, 3)])
assert S.choose(S.parse(T.replace("Two.", " Two. ")), takes, START)[0] is None and S.choose(S.parse(T.replace("Two.", "Two!")), takes, START)[0] == 2 and S.choose(S.parse(T.replace("Two.", "seed: 9\nTwo.")), takes, START)[0] == 2
assert S.choose(S.parse(T), takes, [896, 512, 12.5, ""])[0] == 1 and S.choose(S.parse(T + "\n---\nFour."), takes, START)[0] == 4 and S.choose(S.parse("One.\n---\nTwo."), takes, START)[0] is None
changed, S.changed = S.changed, (heard := []).append                                   # a number that is not there: the nearest that makes sense, and a note
assert S.choose(S.parse(T), takes, START, S.AGAIN, 4)[0] == 3 and "only 3 scenes" in heard.pop() and S.choose(S.parse(T + "\n---\nFour.\n---\nFive."), takes, START, S.AGAIN, 5)[0] == 4 and "Scene 4 is not there" in heard.pop()
assert S.chosen(S.parse("take: 9\nOne."), takes, START) == S.chosen(S.parse("One."), takes, START) and "no take 9" in heard.pop() and not heard; S.changed = changed
assert S.choose(S.parse(T), [], START, S.AGAIN)[0] == 1 and S.seed_of(S.parse("One.\n---\nseed: 9\nTwo.")[1], takes, 42, "t0") == 9
short = dict(scene=1, after="", seconds=5., text="One.", seed=42, early=3)        # ended with 'Take it now': made in full with its own seed, then the next take gets another
assert S.seed_of(S.parse("One.")[0], [short], 42) == 42 and S.seed_of(S.parse("One.")[0], [short, {k: v for k, v in short.items() if k != "early"}], 42) == 42 + S.RETAKE
# together: one pass for neighbours, as shots or as one shot. The rest goes on with a join
five = "seconds: 3\nOne.\n---\nseconds: 3\nTwo.\n---\nseconds: 4\ncut: yes\nThree.\n---\nseconds: 3\nFour.\n---\nseed: 5\nFive."
some = S.parse(five, 2, "Rain.", 10)
assert [(x.first, x.last, x.seconds, x.seed) for x in some] == [(1, 3, 10., None), (4, 4, 3., None), (5, 5, 2., 5)] and some[1].text == "Rain.\n\nFour." and some[0].name == "Scenes 1 to 3"
assert some[0].text.count("Rain.") == 1 and "2 shots" in some[0].text and [some[0].text.index(x) for x in ("Rain.", "Shot 1, from 0 to 3", "One.", "from 3 to 6", "Two.", "Shot 2, from 6 to 10", "Three.")] == sorted(some[0].text.index(x) for x in ("Rain.", "Shot 1, from 0 to 3", "One.", "from 3 to 6", "Two.", "Shot 2, from 6 to 10", "Three."))
assert "without a cut" in S.parse(T, 3, "", 9)[0].text and S.parse(T, 3, "", 5.9) == S.parse(T, 3) and [x.cut for x in S.parse(five, 2, "", 7)] == [False, True, False]
before = list(takes)
takes = []
assert go(five, together=10)[:2] == (1, []) and go(five, together=10)[0::2] == (2, 45) and go(five, S.AGAIN, 2, together=10)[0::2] == (1, 1042) and go(five, together=10)[0] == 2
S.changed = heard.append; S.choose(S.parse(five, together=10), takes, START, S.AGAIN, 6); S.changed = changed; assert "only 5 scenes" in heard.pop(0); heard.clear()
# what is there stays as it was made. A project of 2.8.2 with two finished takes and a third scene to come, then two more: only the new ones are made, together
takes = []
two = "One.\n---\nTwo."
assert [go(two)[0], go(two)[0]] == [1, 2] and all(t.pop("last") for t in takes)                       # 2.8.2 knows no last
new = S.parse(T, together=100, takes=takes, start=START)
assert [(x.first, x.last) for x in new] == [(1, 1), (2, 2), (3, 3)] and S.choose(new, takes, START) == (3, takes[:2]) and go(two, together=100)[0] is None
new = S.parse(T + "\n---\nFour.", together=100, takes=takes, start=START)
assert [(x.first, x.last) for x in new] == [(1, 1), (2, 2), (3, 4)] and go(T + "\n---\nFour.", together=100)[:2] == (3, ["t0", "t1"]) and takes[-1]["last"] == 4
assert go(T + "\n---\nFour.")[0] is None and go(T + "\n---\nFour.", S.AGAIN, 1, together=100)[:2] == (1, []) and takes[-1]["last"] == 1         # made together stays together with 0 too, made alone stays alone
assert [(x.first, x.last) for x in S.parse(T.replace("Two.", "take: 1\nTwo."), together=100, takes=takes, start=START)] == [(1, 1), (2, 2), (3, 3)]
takes = []
apart = "One.\n---\nTwo.\n---\ncut: yes\nThree."
made(S.parse(apart), 3, [])                                           # after a cut, a scene stands by itself: its take stays though those before it are missing
assert [(x.first, x.last) for x in S.parse(apart, together=100, takes=[dict(t, start=[*START[:3], ""]) for t in takes], start=START)] == [(1, 2), (3, 3)]
import time
many = "\n---\n".join(f"Scene {i}. " + "The fox runs through the wood. " * 20 for i in range(100))
takes = [dict(id=f"t{i}", scene=i + 1, take=1, text=x.text, seconds=5., seed=1, asked=None, after=f"t{i - 1}" if i else "", start=START) for i, x in enumerate(S.parse(many))]
begin = time.process_time()
assert len(S.parse(many, together=30, takes=takes, start=START)) == 100 and time.process_time() - begin < 5     # a long project doesn't wait before it starts
# only as many together as the memory allows. What cannot be told counts as enough
span = lambda scenes: [(x.first, x.last) for x in scenes]
assert span(S.parse(T, 3, "", 9, room=lambda seconds, later: seconds <= 6)) == [(1, 2), (3, 3)] and span(S.parse(T, 3, "", 9, room=lambda seconds, later: False)) == [(1, 1), (2, 2), (3, 3)]
E = importlib.import_module(P.__name__.rsplit(".", 1)[0] + ".nodes_estimate")
with open(os.path.join(ROOT, "workflows", "api", "magi2_home_scenes_api.json"), encoding="utf-8") as f:
    graph = json.load(f)
me = next(k for k, n in graph.items() if n["class_type"] == "MAGI2HomeScenes")
asked = E.answer(graph, {"clip": dict(width=640, height=368, fps=12.5, seconds=9.24)}, me=me)
assert graph[asked["sampler"]]["class_type"] == "MAGI2HomeKSampler" and (asked["clip"]["seconds"]["value"], asked["clip"]["width"]["value"], asked["clip"]["steps"]["value"]) == (9.24, 640, 8) and asked["tried"], asked
real, lines, wanted = E.answer, [], []
for result, enough in (({"fits": False}, False), ({"fits": True}, True), ({"fits": False, "wrong": True}, True), (None, True)):
    E.answer = lambda graph, tried, me: wanted.append(tried["clip"]["seconds"]) or {"sampler": "6", "tried": result}
    assert S.room_for(graph, me, 640, 368, 12.5, 1.25, lines.append)(6., False) is enough
assert len(lines) == 1 and "6 s" in lines[0] and "640 x 368" in lines[0]
room = S.room_for(graph, me, 640, 368, 12.5, 1.25, lines.append)
room(6., True), room(6., True)
assert wanted[-1] == 6 + S.TAIL + 1.25 and len(wanted) == 5          # a later scene sees the one before, and each length is asked once
E.answer = lambda *a, **k: 1 / 0
assert S.room_for(graph, me, 640, 368, 12.5, 1.25, lines.append)(6., False) is True and len(lines) == 1
E.answer = real
takes = before
cut = S.parse("One.\n---\ncut: yes\nTwo.\n---\nThree.")
takes = []
for n in (1, 2, 3):
    made(cut, n, S.chosen(cut, takes, START))
made(cut, 1, [])                                                     # another first scene: nothing after a cut depends on it
assert [t["id"] for t in S.chosen(cut, takes, START)] == ["t3", "t1", "t2"]

# the sound: exact lengths, no click
tone = lambda n, phase, rate=44100: .5 * torch.sin(2 * math.pi * 220 * torch.arange(n) / rate + phase).expand(2, -1)
sound, rate = S.one_sound([(tone(round(37 / 12.5 * 44100), 0), 44100), (tone(round(38 / 12.5 * 44100) - 1, 2), 44100), (tone(44100, 4), 44100)], [37, 38, 12], 12.5)
assert sound.shape == (2, round(87 / 12.5 * 44100)) and sound.diff(dim=1).abs().max() < .04 and torch.equal(sound[:, :1000], tone(1000, 0))


# the files, with stand-ins for the VAE and the model: a picture is one grey value
def encode(file, stats, wave, device, interrupt=None):
    return wave[:, :wave.shape[1] // 1024 * 1024].reshape(2, -1, 32, 32).mean(-1).movedim(0, 1).flatten(1) * 4


V.encode, V.decode = encode, lambda file, stats, sound, device, interrupt=None: (sound.reshape(len(sound), 2, 32).movedim(1, 0).flatten(1).repeat_interleave(32, 1) / 4)[None]


class Vae:
    latent_channels = 48

    @staticmethod
    def encode(x):
        grey, out = x.float().mean((1, 2, 3)), torch.zeros(1, 48, (len(x) + 3) // 4, x.shape[1] // 16, x.shape[2] // 16)
        out[0, :4, 0] = grey[0]
        for i in range(1, out.shape[2]):
            out[0, :4, i] = grey[4 * i - 3:4 * i + 1, None, None]
        return out


def pictures(vae, z, check, progress):
    values = torch.cat([z[0, :1, 0, 0, 0], z[0, :4, 1:, 0, 0].T.flatten()])
    return values[:, None, None, None].expand(-1, z.shape[3] * 16, z.shape[4] * 16, 3).clone(), None


F.decode = pictures
K.match = lambda old, new: torch.linspace(0, 1, K.LEVELS)[:, None].expand(-1, 3)      # one grey has no tones to compare: test_continue.py does that


def sampler(latent, number):
    """Fills what is not given: frame i of a scene is (10 * number + 2 * i) / 255"""
    (v, s), (keep, heard) = (x.unbind() for x in (latent["samples"], latent["noise_mask"])) if "noise_mask" in latent else (latent["samples"].unbind(), (torch.ones(1), torch.ones(1)))
    z = torch.zeros_like(v)
    z[0, :4] = ((10 * number + 2 * (4 * torch.arange(v.shape[2])[None] + torch.arange(4)[:, None] - 3).clamp(min=0)) / 255)[..., None, None]
    return {**latent, "samples": NestedTensor([torch.where(keep > 0, z, v), torch.where(heard > 0, torch.full_like(s, .4 * number), s)])}


Scenes, Save, Decode, Load = (nodes.NODE_CLASS_MAPPINGS["MAGI2Home" + x]() for x in ("Scenes", "SaveScene", "Decode", "LoadLatent"))
from comfy_api.latest import InputImpl
with tempfile.TemporaryDirectory() as folder:
    folder_paths.set_output_directory(folder)

    def run(text="seconds: 2\nOne.\n---\nTwo.\n---\nseconds: 1\nThree.", what=S.NEXT, scene=0, **more):
        got = Scenes.make(text, "My film", what, scene, 192, 128, 3., Vae, **more)
        if isinstance(got, dict):
            return got
        prompt, latent, seed, job = got
        out = sampler(latent, job["number"])
        (images,), (audio,), (fps,) = Decode.decode([out], [Vae])
        assert fps == 12.5
        return job["number"], seed, job["old"], Save.save(job, images, audio, out)

    film = lambda got: InputImpl.VideoFromFile(os.path.join(folder, "magi2_scenes/My film", got["ui"]["images"][0]["filename"])).get_components()
    states = [S.MAGI2HomeScenes.IS_CHANGED("My film")]
    first, second, third = [(run(), states.append(S.MAGI2HomeScenes.IS_CHANGED("My film")))[0] for _ in range(3)]
    assert [x[:2] for x in (first, second, third)] == [(1, 42), (2, 43), (3, 44)] and len(set(states)) == 4 and second[2] == 25 and third[2] == 63, [x[:3] for x in (first, second, third)]
    clip = film(third[3])
    assert clip.images.shape == (25 + 38 + 13, 128, 192, 3) and float(clip.frame_rate) == 12.5, (clip.images.shape, clip.frame_rate)
    grey = clip.images[:, 64, 96, 0] * 255
    wanted = torch.cat([10 + 2 * torch.arange(25.), 20 + 2 * torch.arange(1, 39.), 30 + 2 * torch.arange(1, 14.)])
    assert (grey - wanted).abs().max() <= 1.6 and all((x.diff() > 0).all() for x in (grey[:25], grey[25:63], grey[63:])), ("a picture twice or missing", grey - wanted)
    alone = film(first[3])                                           # the pictures of a scene stay exactly as they were coded
    assert torch.equal(alone.images, clip.images[:25])
    assert abs(clip.audio["waveform"].shape[-1] / 44100 - 76 / 12.5) < .05
    base = os.path.join(folder, "magi2_scenes/My film/scenes/")
    end = S.read_end(base + "scene_02_take_1.end.mkv", 12.5)
    heard = []
    images = torch.cat(list(K.pieces(end, heard)))
    assert len(images) == 63 and end.get_frame_rate() == 12.5 and torch.allclose(images[:25, 0, 0, 0] * 255, wanted[:25], atol=.01), "the end is not lossless"
    assert heard[0].shape == (2, round(63 / 12.5 * 44100)), heard[0].shape
    os.rename(base + "scene_02_take_1.latent", os.path.join(folder, "latents", "MAGI-2_x.latent"))
    assert 41 <= len(Decode.decode(Load.load("MAGI-2_x.latent")[0], [Vae])[0][0]) < 45           # with the seconds that were cut off

    done = run()                                                     # nothing left: the finished clip, and nothing is computed
    assert done["ui"]["images"] == third[3]["ui"]["images"] and all(type(x).__name__ == "ExecutionBlocker" for x in done["result"])
    assert run(what=S.AGAIN, scene=2)[:2] == (2, 1043) and run()[:2] == (3, 44) and len(os.listdir(base)) == 5 * 4 - 1
    kept = run("seconds: 2\nOne.\n---\ntake: 1\nTwo.\n---\nseconds: 1\nThree.")
    assert kept["ui"]["images"] == third[3]["ui"]["images"]          # the first clip is back
    assert Scenes.make("Else.", "../../x/y", S.NEXT, 0, 192, 128, 1., Vae)[3]["project"] == "_.._x_y"
    assert run("seconds: 2\nOne.\n---\ncut: yes\nseconds: 1\nNight.")[:3] == (2, 43, 0)
    # the last scene of a film can keep the end that is cut off otherwise. A take without it is made again
    night, ending = (run(f"seconds: 2\nOne.\n---\n{x}cut: yes\nseconds: 1\nNight.") for x in ("", "ending: yes, "))
    assert set(night) == {"ui", "result"} and ending[0] == 2 and len(film(ending[3]).images) == len(film(night).images) + 3 == 25 + 13 + 3 and S.Project("My film").takes[-1]["ending"], ending[:3]

    both = run("seconds: 1\nOne.\n---\nseconds: 1\nTwo.\n---\nseconds: 1\nThree.", together=2.)
    assert both[:3] == (1, 42, 0) and any(f.startswith("scene_01_to_02_take_") for f in os.listdir(base)) and run("seconds: 1\nOne.\n---\nseconds: 1\nTwo.\n---\nseconds: 1\nThree.", together=2.)[:3] == (2, 44, 25)
    # 10 makes as many together as fit. Another number is the user's own: used as typed, with a remark. Workflows from before, without this value, make each scene by itself
    three = "seconds: 3\nOne.\n---\nseconds: 3\nTwo.\n---\nseconds: 3\nThree."
    first = lambda **more: (lambda out: (out[3]["scenes"][0].last, " ".join(out[1][I.NOTES])))(Scenes.make(three, "Together", S.NEXT, 0, 640, 368, 5., Vae, graph=graph, node_id=me, **more))
    E.answer = lambda graph, tried, me: {"sampler": "6", "tried": {"fits": tried["clip"]["seconds"] < 7}}
    assert first(together=10.)[0] == 2 and "fewer scenes are made together" in first(together=10.)[1]
    assert first(together=9.)[0] == 3 and "Trying anyway" in first(together=9.)[1] and "Trying" not in first(together=6.)[1] and first(together=0.)[0] == 1 and first()[0] == 1
    E.answer = real
    # one of them again: all of that pass, and the report says so before it starts
    again = Scenes.make("seconds: 1\nOne.\n---\nseconds: 1\nTwo.\n---\nseconds: 1\nThree.", "My film", S.AGAIN, 2, 192, 128, 3., Vae, together=2.)
    assert again[3]["number"] == 1 and any("Scenes 1 to 2 are one pass" in x for x in again[1][I.NOTES]) and I.NOTES not in both[3]
    # and the values of every scene, so that nobody has to look them up in the workflow
    joined = Scenes.make("seconds: 1\nOne.\n---\nseconds: 1\nTwo.\n---\nseconds: 1\nThree.", "My film", S.AGAIN, 3, 192, 128, 3., Vae, together=2., memory_until=.5, match_detail=1.)[1][I.NOTES]
    assert "together 2" in again[1][I.NOTES][0] and joined[0].startswith("Scene 3 of 3") and any("memory_until 0.5" in x and "match_detail 1" in x for x in joined), joined
    heard = [Scenes.make(f"seconds: 1\nOne.\n---\nseconds: 1\nTwo.\n---\nseconds: 1\nmemory: {m}\nThree.", "My film", S.AGAIN, 3, 192, 128, 3., Vae, together=2.)[1][I.NOTES] for m in ("sound", 5)]
    assert [any(f"memory_seconds 5, memory_scale {x}," in n for n in notes) for notes, x in zip(heard, ("0.05", "0.5"))] == [True, True], heard            # hears the seconds before it, their pictures are too small to be seen

    # twice the frames per second, as the Refiner makes them: also the next scenes, in the size and at the rate of the first
    def twice(text, number):
        prompt, latent, seed, job = Scenes.make(text, "Refined", S.NEXT, 0, 192, 128, 1., Vae)
        assert job["made"] == [192, 128, 12.5] and list(latent["samples"].unbind()[0].shape[-2:]) == [8, 12]
        (images,), (audio,), (fps,) = Decode.decode([sampler(latent, number)], [Vae])
        return job, Save.save(job, images.repeat_interleave(2, 0), audio)
    job, _ = twice("A.\n---\nB.", 1)
    assert job["film"] is None and S.Project("Refined").takes[0]["fps"] == 25
    job, got = twice("A.\n---\nB.", 2)                              # Decode gives 25 already, here doubled once more
    clip = film({"ui": {"images": [{"filename": "../Refined/" + got["ui"]["images"][0]["filename"]}]}})
    assert job["fps"] == job["film"] == 25 and float(clip.frame_rate) == 25 and len(clip.images) == sum(t["frames"] for t in S.Project("Refined").takes) and len(clip.images) == 2 * 25, len(clip.images)
    assert S.rate_in(63, 5.04, 12.5) == 12.5 and S.rate_in(126, 5.04, 12.5) == 25 and S.rate_in(150, 5., 12.5) == 30

    # all scenes: the next run goes into the queue, once for every run, also without a browser
    import server
    put, queue = [], type("Queue", (), dict(currently_running={0: (5, "me", {"1": {}}, {"client_id": "c"}, ["9"], {})}, put=lambda self, x: put.append(x)))()
    server.PromptServer.instance = type("Server", (), dict(prompt_queue=queue, number=9, send_progress_text=lambda *a: None))()
    long = "seconds: 1\nA.\n---\nseconds: 1\nB."
    run(long, S.ALL)
    assert len(put) == 1 and put[0][0] == 9 and put[0][1] != "me" and put[0][2:] == ({"1": {}}, {"client_id": "c"}, ["9"], {}) and not S.go_on()
    queue.currently_running = {1: put[0]}
    run(long, S.ALL)
    assert len(put) == 1                                             # the last one calls nobody

    # for the page: how far each scene is, and nothing is told in the report
    asked = dict(name="Page", run=S.NEXT, scene=0, width=192, height=128, fps=12.5, seconds=1., every_scene="", together=0.)
    how = lambda text="A.\n---\nB.\n---\nC.", **more: [(x["state"], x["take"]) for x in S.progress({**asked, "scenes": text, **more})]
    def step(text="A.\n---\nB.\n---\nC.", what=S.NEXT, scene=0, stop=False, **more):
        prompt, latent, seed, job = Scenes.make(text, "Page", what, scene, 192, 128, 1., Vae, **more)
        during = how(text)
        if stop:
            return during
        (images,), (audio,), _ = Decode.decode([sampler(latent, job["number"])], [Vae])
        return during, Save.save(job, images, audio)["ui"]
    assert how() == [("next", 0), ("", 0), ("", 0)] and not os.path.exists(os.path.join(folder, "magi2_scenes/Page"))      # asking makes no folder
    queue.currently_running = {2: (6, "now", {"1": {"class_type": "MAGI2HomeScenes", "inputs": {"name": "Page"}}}, {}, [], {})}
    during, ui = step()
    assert during == [("running", 0), ("", 0), ("", 0)] and "scene_again" not in ui and how() == [("done", 1), ("next", 0), ("", 0)]
    step(), step()
    assert how() == [("done", 1)] * 3 and how(run=S.AGAIN, scene=2) == [("done", 1), ("next", 1), ("done", 1)]
    during, ui = step(what=S.AGAIN, scene=1)
    assert during[0][0] == "running" and ui["scene_again"] == [1] and how() == [("done", 2), ("next", 0), ("outdated", 0)]
    assert step(stop=True)[1] == ("running", 0)
    queue.currently_running = {}                                     # stopped
    assert how() == [("done", 2), ("next", 0), ("outdated", 0)] and "Page" not in S._making
    step("A.\n---\nB.\n---\nC.", first_frame=torch.full((1, 128, 192, 3), .5))
    assert how(picture=True)[0] == ("done", 3) and how()[0] == ("done", 2)
    S.changed = heard.append
    heard.clear()
    assert how("take: 9\nA.", run=S.AGAIN, scene=7)[0][0] == "next" and not heard
    S.changed = changed
    refused(lambda: how("seconds: 0\nA."), "too small")
print("every scene comes in its turn, takes are kept, and the clip has every picture once")
