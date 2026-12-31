"""Talk: pauses are found, no cut falls into a word, words go to the right scene; and with ComfyUI: every scene gets its part of the recording, which comes back unchanged.
python tests/test_talk.py             the calculation, needs only numpy
python tests/test_talk.py COMFYUI     and the nodes, without a card"""
import importlib.util, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("talk", os.path.join(ROOT, "engine", "talk.py"))
T = importlib.util.module_from_spec(spec); spec.loader.exec_module(T)
rng = np.random.default_rng(3)


def speech(words, rate=24000, noise=0., channels=1):
    """[(seconds of speech, seconds of the pause after it)] -> (made-up speech, [(from, to)] of the words). Syllables with short gaps, and quiet hisses at the ends of words."""
    out, spans, at = [], [], 0.
    for said, rest in words:
        n = round(said * rate)
        t = np.arange(n) / rate
        voice = sum(np.sin(2 * np.pi * 130 * k * t + k) / k for k in range(1, 12)) * (.15 + .85 * np.abs(np.sin(np.pi * 4 * t)))
        gap = (t % .9 > .8) & (t < said - .2)                        # 0.1 s before a t: silent, but no pause
        voice[gap] = 0
        hiss = min(n, round(.12 * rate))
        voice[-hiss:] = rng.normal(0, .12, hiss)
        out += [.2 * voice, np.zeros(round(rest * rate))]
        spans.append((at, at + n / rate))
        at += (n + round(rest * rate)) / rate
    wave = np.concatenate(out)
    wave = wave + rng.normal(0, 1, len(wave)) * noise
    return np.tile(wave, (channels, 1)).astype(np.float32), spans


def right(cut, spans, seconds, longest):
    assert cut[0][0] == 0 and all(a[1] == b[0] for a, b in zip(cut, cut[1:])) and seconds + T.MOMENT - 1e-6 <= cut[-1][1] < seconds + T.MOMENT + T.GRID + 1e-6, cut
    for a, b in cut:
        assert abs(b / T.GRID - round(b / T.GRID)) < 1e-6 and b - a <= longest + T.MOMENT + T.GRID, (a, b)
        assert b == cut[-1][1] or not any(x - .03 < b < y + .03 for x, y in spans), ("in a word", b)


# many recordings: clean, with background noise, two channels, several rates
for turn in range(40):
    words = [(rng.uniform(1, 5), rng.choice([.25, .4, .8])) for _ in range(rng.integers(8, 25))]
    rate = int(rng.choice([8000, 16000, 24000, 44100, 48000]))
    wave, spans = speech(words, rate, [0, .001, .006][turn % 3], 1 + turn % 2)
    found, spoken = T.pauses(wave, rate)
    assert len(found) == len(words) - 1, (turn, len(found), len(words) - 1)
    assert all(abs(a - y) < .06 and abs(b - z) < .06 for (a, b), (_, y), (z, _) in zip(found, spans, spans[1:])), (turn, found, spans)
    seconds = wave.shape[1] / rate
    for longest in (15., 9.):
        cut = T.cuts(found, seconds, longest)
        right(cut, spans, seconds, longest)
        assert len(cut) <= np.ceil(seconds / (longest - 5.8)) and min(b - a for a, b in cut) > 1

# up to 15 s stays one, with a moment after it. A long pause is taken before a short one
assert T.cuts([(5, 6)], 14.9, 15) == [(0., 15.44)] and [round(b, 2) for _, b in T.cuts([(9., 9.3), (10., 11.2), (12., 12.3)], 20., 15)] == [10.56, 20.56]
# no pause: no word is cut, the scene gets longer. Then the next pause is used
wave, spans = speech([(20, .5), (4, .1)])
found, _ = T.pauses(wave, 24000)
cut = T.cuts(found, wave.shape[1] / 24000, 15)
assert len(found) == 1 and len(cut) == 2 and 20 < cut[0][1] < 20.5, cut
for wave in (np.zeros((1, 48000 * 20), np.float32), np.sin(np.arange(48000 * 20) / 20)[None], np.zeros((2, 10)), np.zeros((1, 0))):          # silence, one tone, next to nothing
    found, _ = T.pauses(wave, 48000)
    assert not found and len(T.cuts(found, wave.shape[1] / 48000, 15)) == 1

# words
text = "Good evening. My name is Dora, and I bake bread. Every night at three I light the oven! Then the town is still asleep."
assert T.share(text, [3.2, 3.]) == ["Good evening. My name is Dora, and I bake bread.", "Every night at three I light the oven! Then the town is still asleep."]
for n in (1, 2, 3, 5, 40):
    parts = T.share(text, [1.] * n)
    assert len(parts) == n and " ".join(p for p in parts if p) == text
assert T.share("你好。我是朵拉。今天天气很好。", [1, 2.2, 3]) == ["你好。", "我是朵拉。", "今天天气很好。"] and T.share("", [1, 2]) == ["", ""]
assert T.typed('“Hello\nthere.”\n---\n\n---\nShe said "no".') == ["Hello there.", "She said 'no'."]
assert abs(T.speaking_time("one two three - four", 2.) - 2) < 1e-6 and T.speaking_time("你好世界", 2.) == 1
some = T.lines(text * 6, 15., 2.4)
assert len(some) > 1 and all(2 <= s < 21 for _, s in some) and " ".join(w for w, _ in some) == T.typed(text * 6)[0]
assert [w for w, _ in T.lines("One.\n---\nTwo.", 15, 2.4)] == ["One.", "Two."]
first, second = T.prompt("Hello.", "calm", "", "Snow falls"), T.prompt("", "natural", "The man", first=False)
assert first.startswith('The person in the first picture looks into the camera and says in a calm, even voice: "Hello." The lips') and "Snow falls. One" in first and "finishes the last sentence, takes a breath, and then speaks into the camera" in second and '"' not in second
assert T.prompt("Hi.", "sad", "", voice=True).startswith("ref_1: the voice.") and "with the voice from ref_1" in T.prompt("Hi.", "sad", "", voice=True)
assert T.scenes([(5, "A."), (6.4, "B."), (2, "C.")]) == "seconds: 5.00\nA.\n---\nseconds: 6.40\nmemory: 0\nB.\n---\nseconds: 2.00\nmemory: 0\nC."            # the second and third see only the last picture before them
two = [(5, "A."), (6, "B.")]                                         # no recording: the second scene sees and hears the last second of the first, so that the voice goes on. Typed words: the film keeps its last quarter of a second
assert T.scenes(two, voice=False, typed=True) == "seconds: 5.00\nA.\n---\nseconds: 6.00\nmemory: 0\noverlap: 1\nending: yes\nB." and T.scenes(two, ["memory: 8"], False).endswith("6.00\nmemory: 8\nB.")
assert T.scenes(two, typed=True).endswith("6.00\nmemory: 0\nending: yes\nB.") and T.scenes(two[:1], voice=False, typed=True) == "seconds: 5.00\nending: yes\nA." and T.scenes(two, ["overlap: 2"], False).endswith("memory: 0\noverlap: 2\nB.")
a, b = T.lines("One two three four five six seven.\n---\nOne two three four five six seven.", 15, 2.4); assert T.LAST - T.GRID < b[1] - a[1] < T.LAST + T.GRID        # the last scene ends later
assert T.sees("Snow falls.\nmemory: 8") == ([], "Snow falls.\nmemory: 8") and T.sees("memory: 8, overlap: 1.5s\nSnow falls.") == (["memory: 8", "overlap: 1.5"], "Snow falls.") and T.sees("memory: sound") == (["memory: sound"], "") and T.sees("") == ([], "")
assert T.scenes([(5, "A."), (6, "B.")], ["overlap: 1"]).endswith("memory: 0\noverlap: 1\nB.") and T.scenes([(5, "A."), (6, "B.")], ["Memory: 8"]) == "seconds: 5.00\nA.\n---\nseconds: 6.00\nMemory: 8\nB."      # what the user typed stays
assert T.size(1000, 1000, 896 * 512) == (672, 672) and T.size(1920, 1080, 640 * 368) == (640, 368)
print("no cut falls into a word, and every word has its scene")

if len(sys.argv) > 1:
    COMFY = os.path.abspath(sys.argv[1])
    sys.path.insert(0, COMFY); os.chdir(COMFY); sys.argv = ["main.py"]
    from comfy.cli_args import args
    args.cpu = True
    import asyncio, importlib, json, logging, tempfile
    import torch, folder_paths, nodes
    torch.set_num_threads(2)                                          # many small steps: more threads only wait for each other
    assert asyncio.run(nodes.load_custom_node(ROOT)), "the nodes did not load"
    N = {k: nodes.NODE_CLASS_MAPPINGS["MAGI2Home" + k] for k in ("Talk", "Scenes", "SaveScene", "Decode", "EmptyLatent")}
    S = sys.modules[N["Scenes"].__module__]
    K, V, F, I = (importlib.import_module(S.__package__ + "." + name) for name in ("continued", "ear_vae", "frames", "inputs"))
    P = sys.modules[S.__package__.rsplit(".", 1)[0] + ".nodes"]
    K._part = P._part = I._part = lambda name, what: name
    logging.getLogger("MAGI-2 Home").setLevel(logging.ERROR)
    from comfy.nested_tensor import NestedTensor
    # stand-ins for the VAEs and the model
    V.encode = lambda file, stats, wave, device, interrupt=None: wave[:, :wave.shape[1] // 1024 * 1024].reshape(2, -1, 32, 32).mean(-1).movedim(0, 1).flatten(1) * 4
    V.decode = lambda file, stats, sound, device, interrupt=None: (sound.reshape(len(sound), 2, 32).movedim(1, 0).flatten(1).repeat_interleave(32, 1) / 4)[None]

    class Vae:
        latent_channels = 48

        @staticmethod
        def encode(x):
            return torch.zeros(1, 48, (len(x) + 3) // 4, x.shape[1] // 16, x.shape[2] // 16) + x.float().mean()

    F.decode = lambda vae, z, check, progress: (torch.full((4 * z.shape[2] - 3, z.shape[3] * 16, z.shape[4] * 16, 3), .5), None)
    K.match = lambda old, new: torch.linspace(0, 1, K.LEVELS)[:, None].expand(-1, 3)
    picture = torch.rand(1, 160, 240, 3)

    def film(text, name, sound, rate=None, **more):
        """All scenes, one Run each. Returns the takes and the sound of the whole clip"""
        while True:
            got = N["Scenes"]().make(text, name, S.NEXT, 0, 192, 128, 5., Vae, guide_audio=sound, **more)
            if isinstance(got, dict):
                break
            _, latent, _, job = got
            (v, s), (keep, heard) = latent["samples"].unbind(), latent["noise_mask"].unbind() if "noise_mask" in latent else (torch.ones(1), torch.ones(1))
            out = {**latent, "samples": NestedTensor([v, torch.where(heard > 0, torch.full_like(s, .4), s)])}
            (images,), (audio,), (fps,) = N["Decode"]().decode([out], [Vae])
            N["SaveScene"]().save(job, images, audio, out)
        p = S.Project(name)
        return p.takes, S.one_sound([S.read_wave(p.path(t, ".wav")) for t in p.takes], [t["frames"] for t in p.takes], p.takes[0]["fps"])

    with tempfile.TemporaryDirectory() as folder:
        folder_paths.set_output_directory(folder)
        for rate, channels in ((44100, 2), (16000, 1)):
            wave, spans = speech([(3, .5), (4, .6), (2.5, .4), (3, .5), (2, .3)], rate, .0005, channels)
            sound = {"waveform": torch.from_numpy(wave)[None], "sample_rate": rate}
            got = N["Talk"]().make(picture, "One is here. Two is here. Three is here. Four is here. Five is here.", "calm", "640 x 368", audio=sound, longest_scene=6.)
            text, guide, width, height, refs, latents = got["result"]
            parts = S.parse(text)
            assert [p.memory for p in parts] == [None] + [0.] * (len(parts) - 1) and not any(p.overlap is not None or p.ending for p in parts), text
            assert len(parts) >= 3 and refs is latents is None and abs(width / height - 1.5) < .1 and guide["waveform"].shape[-1] > wave.shape[1] and got["ui"]["magi2_talk"][0]["scenes"] == text
            takes, (heard, r) = film(text, f"Talk {rate}", guide, first_frame=picture)
            assert len(takes) == len(parts) and r == rate, r
            given = torch.from_numpy(wave).expand(2, -1)
            off = (heard[:, :given.shape[1]] - given).abs()
            assert off.max() < .004 and off.median() < 5e-5, ("the recording was changed or moved", off.max(), off.median())
            assert abs(heard.shape[1] / rate - sum(p.seconds for p in parts)) < .01
            n = len(takes)
            film(text, f"Talk {rate}", guide, first_frame=picture)
            assert len(S.Project(f"Talk {rate}").takes) == n         # all are there
        assert len(film(text, "Talk 16000", {**guide, "waveform": guide["waveform"] * .5}, first_frame=picture)[0]) == 2 * n                    # another recording: new scenes
        # any scenes, a sound that ends in the second: after it the model's
        takes, (heard, r) = film("seconds: 2\nA.\n---\nseconds: 2\nB.\n---\ncut: yes\nseconds: 1\nC.", "Song", {"waveform": sound["waveform"][..., :3 * 16000], "sample_rate": 16000})
        assert r == 44100 and len(takes) == 3 and heard[:, -20000:].std() < 1e-3 and heard[0, -1] > .05, (r, heard[0, -1])
        # only words, and only the voice
        text, guide, *_, refs, latents = N["Talk"]().make(picture, "Hello, I am Dora.", "natural", "896 x 512")["result"]
        assert guide is refs is latents is None and len(S.parse(text)) == 1 and '"Hello, I am Dora."' in text and S.parse(text)[0].ending
        text = N["Talk"]().make(picture, "Hello, I am Dora.\n---\nI bake bread.\n---\nCome in.", "natural", "896 x 512")["result"][0]
        parts = S.parse(text)
        assert [(p.memory, p.overlap, p.ending) for p in parts] == [(None, None, False), (0., 1., False), (0., 1., True)], text
        text, guide, *_, refs, latents = N["Talk"]().make(picture, "Hello, I am Dora.", "natural", "896 x 512", audio=sound, recording="only use its voice")["result"]
        assert guide is None and len(refs.groups) == 1 and len(latents.audios) == 1 and "voice from ref_1" in text and S.parse(text)[0].ending
        for more in ({}, dict(audio=sound, recording="only use its voice")):
            try:
                N["Talk"]().make(picture, " ", "natural", "896 x 512", **more)
            except S.SetupError as e:
                assert "words" in str(e)
            else:
                raise AssertionError("no words, and nobody says so")
    print("every scene has its part of the recording, unchanged")
