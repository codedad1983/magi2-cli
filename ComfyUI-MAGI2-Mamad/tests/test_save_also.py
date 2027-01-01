"""'Save Clip': the further file beside the clip, and subtitles in the picture. All pictures and sounds are synthetic.
python tests/test_save_also.py COMFYUI [PICTURE.jpg], without a card, with FFmpeg"""
import asyncio, json, os, subprocess, sys, tempfile, wave
from pathlib import Path
ROOT, COMFY = os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.abspath(sys.argv[1])
SHOW = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else None
sys.path.insert(0, COMFY); os.chdir(COMFY); sys.argv = ["main.py"]
from comfy.cli_args import args
args.cpu = True
import numpy as np
import torch
from PIL import Image
import folder_paths, nodes
assert asyncio.run(nodes.load_custom_node(ROOT)), "the nodes did not load"
Node = nodes.NODE_CLASS_MAPPINGS["MAGI2HomeSaveClip"]
A = sys.modules[Node.__module__].save_also
torch.set_num_threads(2)

# subtitles: files and plain lines
srt = "\ufeff1\r\n00:00:00,400 --> 00:00:01,200\r\n<i>They are</i>\r\nhard to spot.\r\n\r\n2\r\n00:01:02.5 --> 01:00:03,250\r\nLate\r\n"
assert A.lines(srt, 5) == [(.4, 1.2, "They are\nhard to spot."), (62.5, 3603.25, "Late")]
assert A.lines("WEBVTT\n\n00:01.000 --> 00:02.000 align:start\nHello\n", 5) == [(1., 2., "Hello")]
short, long = A.lines("Hi.\n\nThis one is much longer.\n", 5)
assert short[0] == 0 and short[1] == long[0] and long[1] == 5 and long[1] - long[0] > 2 * short[1] and A.lines(" \n", 5) == []
assert sum(A._times(100, 24)) == round(100000 / 24) and set(A._times(9, 12.5)) == {80}

base = Path(tempfile.mkdtemp())
folder_paths.set_output_directory(str(base))
y, x = torch.meshgrid(torch.linspace(0, 1, 360), torch.linspace(0, 1, 720), indexing="ij")
clip = torch.stack([torch.stack([x, y, (x + i / 25) % 1], -1) * .7 for i in range(25)])
tone = .3 * torch.sin(torch.arange(2 * 44100) / 44100 * 2764)
audio = dict(waveform=torch.stack([tone, -tone])[None], sample_rate=44100)


def save(**more):
    out = Node().save(clip, 12.5, "H.264", "high", False, more.pop("name", "a"), False, "AAC", True, audio=more.pop("audio", audio), **more)
    return base / out["ui"]["images"][0]["filename"], out["ui"]["magi2_saved"][0]


movie, says = save()
assert "also" not in says and [p.name for p in base.iterdir()] == ["a_00001.mp4"]
for what, ending, size in ((A.GIF, ".gif", (640, 320)), (A.WEBP, ".webp", (720, 360))):
    movie, says = save(also=what)
    picture = Image.open(movie.with_suffix(ending))
    assert picture.n_frames == 25 and picture.size == size and f"also {movie.stem}{ending}" in says, (says, picture.size, picture.n_frames)
    times = []
    for i in range(25):
        picture.seek(i); picture.load()
        times.append(picture.info["duration"])
    picture.seek(24)
    shown = torch.from_numpy(np.asarray(picture.convert("RGB").resize((720, 360)))).float() / 255
    assert sum(times) == 2000 and (shown - clip[24]).abs().mean() < .04 and picture.info.get("loop") == 0, (times, (shown - clip[24]).abs().mean())
    print(says)
movie, says = save(also=A.PICTURES, subtitles="Not in the pictures", show_settings="on")
files = sorted((base / movie.stem).iterdir())
assert len(files) == 25 and files[0].name == "00001.png" and (torch.from_numpy(np.asarray(Image.open(files[7]))) - (clip[7] * 255).round()).abs().max() <= 1
movie, says = save(also=A.SOUND)
with wave.open(str(movie.with_suffix(".wav"))) as w:
    assert (w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()) == (2, 3, 44100, 88200)
    raw = np.frombuffer(w.readframes(100), "u1").reshape(-1, 2, 3).astype("i4")
heard = ((raw[..., 0] | raw[..., 1] << 8 | raw[..., 2] << 16) << 8 >> 8) / (2 ** 23 - 1)
assert np.abs(heard[:, 0] - tone[:100].numpy()).max() < 1e-6 and np.abs(heard[:, 1] + tone[:100].numpy()).max() < 1e-6
assert "no sound to save" in save(also=A.SOUND, audio=None)[1]

# an older file keeps its name, and a fault costs only the further file
(base / "b_00001.gif").write_bytes(b"old")
movie, says = save(name="b", also=A.GIF)
assert "b_00001_2.gif" in says and (base / "b_00001.gif").read_bytes() == b"old"
good, A.save = A.save, lambda *a, **k: (_ for _ in ()).throw(OSError("full"))
movie, says = save(name="c", also=A.GIF)
A.save = good
assert movie.stat().st_size and "could not be written" in says and not [p for p in base.iterdir() if p.name.startswith("tmp")]

# subtitles are in the picture in their time, and nowhere else
drawn, notes = A.subtitled(clip, 12.5, "1\n00:00:00,400 --> 00:00:01,200\nThey are very hard to spot, she whispers, and does not turn around to the moose.\n\n2\n00:00:09,000 --> 00:00:10,000\nLate\n")
frames = list(drawn)
assert drawn.shape == clip.shape and len(drawn) == 25 and notes == ["1 of 2 subtitles begin after the clip's end"]
changed = [i for i, f in enumerate(frames) if not torch.equal(f, clip[i])]
assert changed == list(range(5, 15)), changed
d = (frames[7] - clip[7]).abs().amax(-1)
assert not d[:180].any() and not d[-15:].any() and not d[:, :30].any() and not d[:, -30:].any() and frames[7].max() > .99 and (frames[7] - clip[7]).min() < -.3
tall = torch.full((3, 640, 368, 3), .5)
words = "\u5979\u8f7b\u58f0\u8bf4" * 12
tall_drawn, notes = A.subtitled(tall, 12.5, words)
assert not (list(tall_drawn)[0] != .5)[:, :15].any() and len(list(tall_drawn)) == 3
print("letters that this PC lacks:", notes)
assert A.subtitled(clip, 12.5, "1\n-->\n")[1] == ["no subtitles found in the text"]
movie, says = save(subtitles="Hello\nThere", show_settings="on")
info = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_streams", "-of", "json", movie]))["streams"][0]
assert info["height"] > 360 and info["nb_frames"] == "25"
if SHOW:
    Image.fromarray((torch.cat([frames[7][100:], clip[7][100:]]) * 255).byte().numpy()).save(SHOW, quality=80)
print("GIF, WebP, pictures and sound lie beside the clip, subtitles are in the picture in their time")
