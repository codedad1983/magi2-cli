"""Compare Clips: every layout, clips that differ in size, length and frame rate, whose sound, the enlarged part, names, and few frames in the RAM.
python tests/test_compare.py COMFYUI, without a card. With a folder behind it, the videos stay there."""
import asyncio, importlib, os, sys, tempfile
from fractions import Fraction
ROOT, COMFY = os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.abspath(sys.argv[1])
KEEP = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else None
sys.path.insert(0, COMFY); os.chdir(COMFY); sys.argv = ["main.py"]
from comfy.cli_args import args
args.cpu = True
import torch
import execution, folder_paths, nodes
from comfy_api.latest import InputImpl, Types, _io
assert asyncio.run(nodes.load_custom_node(ROOT)), "the nodes did not load"
Node = nodes.NODE_CLASS_MAPPINGS["MAGI2HomeCompareClips"]
M = sys.modules[Node.__module__]
NEUTRAL = dict(names="", layout="auto", sound_from=1, zoom=1., zoom_x=.5, zoom_y=.5, zoom_shows="only the part", line_seconds=4., difference_strength=4., name_size=1., width=0, fps=12.5)
folder = KEEP or tempfile.mkdtemp()
os.makedirs(folder, exist_ok=True)
folder_paths.set_temp_directory(folder)


def tone(seconds, hz, rate=44100):
    return {"waveform": (.3 * torch.sin(torch.arange(round(seconds * rate)) * 2 * torch.pi * hz / rate)).expand(1, 2, -1), "sample_rate": rate}


def plain(n, w, h, colour):
    """A clip in one colour that gets a little brighter, with a white square in its upper left corner"""
    x = torch.tensor(colour).view(1, 1, 1, 3).expand(n, h, w, 3) * torch.linspace(.8, 1, n).view(-1, 1, 1, 1)
    x[:, :h // 8, :h // 8] = 1
    return x


def film(images, audio, fps):
    return InputImpl.VideoFromComponents(Types.VideoComponents(images=images, audio=audio, frame_rate=Fraction(fps)))


def run(*clips, **more):
    """As ComfyUI calls the node: every input is a list"""
    inputs = {f"clips.clip_{i}": x if isinstance(x, list) else [x] for i, x in enumerate(clips, 1)}
    inputs.update({k: v if isinstance(v, list) else [v] for k, v in {**NEUTRAL, **more}.items()})
    kinds = Node.INPUT_TYPES()
    out, _, v3 = _io.get_finalized_class_inputs(kinds, {k: None for k in inputs})
    v3["hidden_inputs"] = {}
    result, = asyncio.run(execution._async_map_node_over_list("test", "1", Node, inputs, "EXECUTE_NORMALIZED", v3_data=v3))
    video = result.result[0]
    parts = video.get_components()
    print(f"{more.get('layout', 'auto'):20} {len(parts.images)} frames, {parts.images.shape[2]} x {parts.images.shape[1]}, {float(parts.frame_rate):g} fps", os.path.basename(video.get_stream_source()))
    return parts


def near(pixel, colour, off=.06):
    assert (pixel - torch.tensor(colour)).abs().max() < off, (pixel, colour)


def pitch(audio, a, b):
    wave, rate = audio["waveform"][0, 0], audio["sample_rate"]
    x = wave[round(a * rate):round(b * rate)]
    return 0 if x.abs().max() < .02 else round(torch.fft.rfft(x).abs().argmax().item() * rate / len(x))


RED, GREEN, BLUE, GREY = (.8, .1, .1), (.1, .7, .1), (.1, .1, .8), (.5, .5, .5)
red, green, blue = film(plain(38, 320, 184, RED), tone(3.04, 440), 12.5), film(plain(50, 448, 256, GREEN), tone(2, 880), 25), film(plain(24, 184, 320, BLUE), None, 24)

# what fits best
assert [M.columns(n, 896, 512) for n in (1, 2, 3, 4)] == [1, 1, 2, 2] and [M.columns(n, 512, 896) for n in (2, 3, 4)] == [2, 3, 4]

# letters that Pillow's own font lacks: from a font of the PC, or a similar letter
from PIL import ImageFont
assert M.lacks(ImageFont.load_default(40), "896×512") and not M.lacks(ImageFont.load_default(40), "Abc, 1.5 s")
word, make = M.letters("896×512")
assert word in ("896×512", "896x512") and not M.lacks(make(40), word)

# one above the other: another size, length and frame rate. The shorter one holds its last picture. The sound is that of the first
x = run(red, green, names="LoRA 0.8, 8 steps\n16 steps")
assert x.images.shape[2] == 448 and len(x.images) == 76 and x.frame_rate == 25
h = x.images.shape[1] // 2
near(x.images[-1, 128, 224], RED), near(x.images[-1, h + 128, 224], GREEN), near(x.images[0, 128, 224], [.8 * c for c in RED])
assert x.images[0, 260:h - 6].max() > .9 and x.images[0, 260:h - 6, :60].max() < .1                               # a name in the middle of its bar
assert pitch(x.audio, .2, 2.8) == 440 and abs(x.audio["waveform"].shape[-1] / x.audio["sample_rate"] - 3.04) < .05
assert pitch(run(red, green, sound_from=2).audio, .2, 1.8) == 880 and pitch(run(red, green, sound_from=0).audio, .2, 1.8) == 0
assert pitch(run(blue, green).audio, .2, 1.8) == 880                                                        # the first has none

# three shapes in a grid, no names
x = run(red, green, blue, layout="grid", name_size=0.)
assert x.images.shape[1:3] == (512, 896)
near(x.images[0, 384, 448], [.8 * c for c in BLUE]), near(x.images[0, 384, 100], (0, 0, 0)), near(x.images[0, 128, 5], [.8 * c for c in RED])
assert run(red, green, blue, layout="side by side").images.shape[2] == 1344 and run(red, green, blue, layout="side by side", width=640).images.shape[2] == 640

# columns: as many as wanted, never more than clips, 0 as before
of = lambda n, wanted, layout="auto": M.Board(layout, [""] * n, (448, 256), (448, 256), 0., 0, wanted).across
assert of(6, 3) == 3 and of(6, 0) == M.columns(6, 448, 256) == 2 and of(6, 9) == 6 and of(4, 1, "grid") == 1 and of(4, 3, "side by side") == 4
assert run(red, green, blue, columns=3, name_size=0.).images.shape[1:3] == (256, 1344)

# a line that moves
x = run(red, green, layout="moving line", line_seconds=2., names="old\nnew")
near(x.images[0, 128, 200], [.8 * c for c in RED], .08), near(x.images[0, 128, 250], [.8 * c for c in GREEN], .08)
assert x.images[12, 128, 350, 0] > .5 and x.images[37, 128, 100, 1] > .5

# the difference to the first
x = run(film(plain(20, 320, 184, GREY), None, 12.5), film(plain(20, 320, 184, (.5, .6, .5)), None, 12.5), film(plain(20, 320, 184, GREY), None, 12.5), layout="difference", names="A\nB\nC", difference_strength=5.)
near(x.images[-1, 92, 160], (0, .5, 0)), near(x.images[-1, x.images.shape[1] // 2 + 92, 160], (0, 0, 0))

# one after the other, each with its own sound
x = run(red, green, blue, layout="one after the other", names="one\ntwo\nthree")
assert len(x.images) == 76 + 50 + 25 and pitch(x.audio, .2, 2.8) == 440 and pitch(x.audio, 3.2, 4.8) == 880 and pitch(x.audio, 5.2, 5.9) == 0
near(x.images[100, 128, 224], GREEN, .1), near(x.images[-1, 128, 224], BLUE)

# the same part of both, alone and beside the whole picture
x = run(red, green, zoom=8., zoom_x=0., zoom_y=0.)
near(x.images[0, 100, 100], (1, 1, 1)), near(x.images[0, x.images.shape[1] // 2 + 100, 100], (1, 1, 1))
x = run(red, green, layout="side by side", zoom=8., zoom_x=0., zoom_y=0., zoom_shows="whole picture and part")
near(x.images[0, 128, 224], [.8 * c for c in RED]), near(x.images[0, 256 + 100, 100], (1, 1, 1)), near(x.images[0, 256 + 100, 448 + 100], (1, 1, 1))

# several clips from one Decode: pictures, sounds and frame rates come as lists. A still beside them
some = [plain(25, 320, 184, RED), plain(50, 320, 184, GREEN)]
x = run(some, plain(1, 320, 184, BLUE), audio=[tone(2, 440), tone(2, 660)], fps=[12.5, 25.], sound_from=2, layout="side by side", names="漢字 Ünï\n \nstill")
assert x.images.shape[2] == 960 and len(x.images) == 50 and pitch(x.audio, .2, 1.8) == 660
near(x.images[-1, 92, 800], [.8 * c for c in BLUE])      # a clip of one picture is the darkest one
assert run(*some, *some, *some, layout="grid").images.shape[2] == 960

# a long clip never lies in the RAM as a whole
path = os.path.join(folder, "long.mp4")
film(plain(200, 320, 192, RED), tone(8, 440), 25).save_to(path)
kept = []


class Watched(InputImpl.VideoFromFile):
    def get_components(self):
        raise AssertionError("read in one go")


clip = M.Clip(Watched(path), 0)
for i in range(200):
    clip.frame(i, 25)
    kept.append(len(clip.part))
assert max(kept) == M.AT_ONCE and not clip.ended and clip.frame(200, 25) is not None and clip.ended and clip.sound().seconds > 7.9

# Save Video copies it without coding it again
one = M.MAGI2HomeCompareClips
video = InputImpl.VideoFromFile(max((os.path.join(folder, f) for f in os.listdir(folder) if f.startswith("magi2_compare")), key=os.path.getmtime))
copy = os.path.join(folder, "copy.mp4")
video.save_to(copy)
assert torch.equal(video.get_components().images, InputImpl.VideoFromFile(copy).get_components().images)
print("all right")
