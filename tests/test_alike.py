"""'leave out what looks alike': which tokens of the references stay, that they keep their positions, and that nothing changes without it.
python tests/test_alike.py COMFYUI, without a card and without weights"""
import asyncio
import importlib
import inspect
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMFY = os.path.abspath(sys.argv[1])
sys.path.insert(0, COMFY)
os.chdir(COMFY)
sys.argv = ["main.py"]
from comfy.cli_args import args
args.cpu = True
import torch
import nodes
assert asyncio.run(nodes.load_custom_node(ROOT)), "the nodes did not load"

Encode = nodes.NODE_CLASS_MAPPINGS["MAGI2HomeEncodeReferences"]
PACK = Encode.__module__.removesuffix(".engine.inputs")
A, E, L, M, MANY, N, R, S = (importlib.import_module(f"{PACK}.{name}") for name in (
    "engine.alike", "engine.estimate", "engine.layout", "engine.model", "engine.many_references", "nodes_estimate", "engine.references", "engine.settings"))
torch.manual_seed(1)


def refused(call):
    try:
        call()
    except ValueError:                                     # BadReference is one too
        return True
    return False


# one picture: a smooth area with a detailed square
flat = torch.linspace(.5, 1.5, 48)[:, None, None, None].expand(48, 1, 16, 16).clone()
scene = flat.clone()
scene[:, 0, 5:11, 5:11] = 2 * torch.randn(48, 6, 6)
stay = A.kept(scene, .45)
assert len(stay) == round(256 * .55)
square = {y * 16 + x for y in range(5, 11) for x in range(5, 11)}
assert square <= set(stay.tolist())
quarters = {(int(i) // 16 // 8, int(i) % 16 // 8) for i in stay}
assert len(quarters) == 4                                  # something of every corner is left

# off, and nothing alike
assert A.kept(scene, 0.) is None
assert A.kept(torch.randn(48, 1, 12, 12), .5) is None
for wrong in (-.1, 1., float("nan")):
    assert refused(lambda: A.kept(scene, wrong))

# one flat colour, black, very small ones, and nearly everything
assert len(A.kept(flat, .5)) == 128
for shape in ((48, 1, 1, 1), (48, 1, 1, 6), (48, 5, 1, 1), (48, 4, 1, 5), (48, 1, 16, 16)):
    for value in (0., 2.5):
        for share in (1e-6, .3, .95):
            stay = A.kept(torch.full(shape, value), share)
            total = shape[1] * shape[2] * shape[3]
            assert stay is None or A._in_order(stay, total)

# both sides of an edge stay, however much may go
edge = torch.zeros(48, 1, 8, 8)
edge[0, 0, :, :4] = 1
edge[1, 0, :, 4:] = 1
stay = set(A.kept(edge, .95).tolist())
assert {y * 8 + x for y in range(8) for x in (3, 4)} <= stay

# a video: the first frame and what moves stay, what repeats goes
still = torch.randn(48, 1, 8, 8).repeat(1, 6, 1, 1)
still[:, 1:, 2:5, 2:5] = 2 * torch.randn(48, 5, 3, 3)
stay = set(A.kept(still, .45).tolist())
assert set(range(64)) <= stay
assert {t * 64 + y * 8 + x for t in range(6) for y in range(2, 5) for x in range(2, 5)} <= stay
angle = torch.linspace(0, torch.pi / 2, 20)                # a slow change: later frames are left too
slow = torch.zeros(48, 20, 2, 2)
slow[0] = angle.cos()[:, None, None]
slow[1] = angle.sin()[:, None, None]
assert int(A.kept(slow, .6)[-1]) // 4 >= 12

# the black border goes first
top, bottom, left, right = R.border(1000, 500, .5, 0)
fitted = R.fit_image(torch.full((500, 1000, 3), 200, dtype=torch.uint8).numpy(), .5)[0]
bright = fitted.max(-1) > 0
assert not bright[:top * 16].any() and not bright[bottom * 16:].any() and not bright[:, :left * 16].any() and not bright[:, right * 16:].any()
assert bright[top * 16:bottom * 16, left * 16:right * 16].any(1).all()
stay = A.kept(torch.randn(48, 1, 10, 10), .2, (2, 8, 0, 10))
assert stay.tolist() == list(range(20, 80))


# several references of every kind through the nodes, in a mixed order
def picture(seed, height=96, width=96):
    return torch.rand(1, height, width, 3, generator=torch.Generator().manual_seed(seed))


sound = {"waveform": torch.full((1, 2, 3 * 16000), .1), "sample_rate": 16000}
film = torch.rand(1, 64, 96, 3).repeat(30, 1, 1, 1)
given = {"ref_1": film, "ref_2": picture(1), "ref_3": sound, "ref_4": picture(2, 64, 200)}


def latent(frames):
    """As the VAE: one latent frame for the first and for every four more. The left half is smooth."""
    shape = 48, (len(frames) + 3) // 4, frames.shape[1] // 16, frames.shape[2] // 16
    x = torch.randn(shape, generator=torch.Generator().manual_seed(shape[2]))
    x[..., :shape[3] // 2] = 1.
    return x


def encode(bundle, **more):
    return R.encode(bundle, latent, lambda wave: torch.ones(12, 64), image_scale=.25, **more)


whole = encode(MANY.gather(given))
less = encode(MANY.gather(given), leave_out=.4)
assert whole.keep is None and "ref_keep" not in whole
assert len(less.keep) == 3 and all(stay is not None for stay in less.keep)
assert R.count(less) < R.count(whole)
for kind in ("ref_audios", "ref_images", "ref_videos"):
    assert all(torch.equal(a, b) for a, b in zip(whole[kind], less[kind], strict=True))

# the field in 'References' is for the references of that node alone
some = encode(MANY.gather({"ref_1": picture(1)}, MANY.gather({"ref_1": picture(2)}, leave_out=.4)))
assert some.keep[0] is None and some.keep[1] is not None
assert R.share("all", .5) == 0 and R.share("leave out what looks alike", .5) == .5
for name, node in (("Encode", Encode.INPUT_TYPES()), ("References", MANY.MAGI2HomeReferences.INPUT_TYPES())):
    fields = node["optional"]
    assert {"detail", "leave_out"} <= set(fields) and fields["detail"][1]["default"] == "all", name


# in the clip: the same tokens at the same positions
class Card:
    device = torch.device("cpu")

    def project(self, text):
        return text


text = torch.randn(17, 5120)


def clip(refs):
    ready = R.ready(refs, None, "cpu") if refs is not None else None
    return M.Clip(Card(), text, 64, 64, 1., 42, refs=ready)


full, short = clip(whole), clip(less)
places = torch.arange(full.V)                              # the numbers of the tokens of `full` that `short` has
at = full.V
stays = [places]
for x, stay in zip((*less.images, *less.videos), less.keep, strict=True):
    stays.append(at + stay)
    at += x[0].numel()
assert at == full.S
seen = torch.cat(stays[1:])
stays.append(torch.arange(full.S, full.T))
assert torch.equal(short.rope, full.rope[torch.cat(stays)])
assert torch.equal(short.refs[0], full.refs[0][seen - full.V])
assert torch.equal(short.refs[1], full.refs[1])
assert torch.equal(short.video, full.video) and torch.equal(short.audio, full.audio)
assert short.T == sum(short.sizes) == len(short.rope) == L.token_count(64, 64, 1., 17, refs=less)
assert short.sizes[1:] == full.sizes[1:]

# pictures_after: the first step sees noise in the place of the pictures, the later ones the pictures. Videos, sounds, sizes and positions stay
W = importlib.import_module(f"{PACK}.engine.when")
levels = [L.SHIFT * s / (1 + (L.SHIFT - 1) * s) for s in (1 - i / 8 for i in range(8))]
for after, hidden in ((0., 0), (.1, 1), (.125, 1), (.2, 2), (1., 8)):
    late = encode(MANY.gather(given), leave_out=.4)
    late.pictures_after = after
    dark = clip(late)
    assert [W.hides(dark, level) for level in levels] == [True] * hidden + [False] * (8 - hidden), after
    assert dark.T == short.T and torch.equal(dark.rope, short.rope)
    times = torch.zeros(dark.T)
    assert torch.equal(W.looks(dark, times), short.refs[0]) and not times.any()
    if not after:
        assert not dark.pictures
        continue
    dark.hidden = True
    rows, number = W.looks(dark, times), sum(len(stay) for stay in late.keep[:2])
    assert dark.pictures == number and torch.equal(rows[number:], short.refs[0][number:]) and not torch.equal(rows[:number], short.refs[0][:number])
    assert .9 < rows[:number].std() < 1.1
    assert times.nonzero().flatten().tolist() == list(range(dark.V, dark.V + number)) and times.max() == 1
only_film = encode(MANY.gather({"ref_1": film}))
only_film.pictures_after = .1
assert not W.hides(clip(only_film), 1.)                    # a video is there from the first step on
default = Encode.INPUT_TYPES()["optional"]["pictures_after"][1]["default"]
assert default == .1 and inspect.signature(Encode.encode).parameters["pictures_after"].default == 0      # an old workflow gives the same clip

# off: the tokens and positions of before
rope = L.rope(full.grid, full.A, 17, Card.device, L.FPS, R.ready(whole, None, "cpu"))
assert torch.equal(full.rope, rope)
assert torch.equal(full.refs[0], torch.cat([L.tokens(x) for x in (*whole.images, *whole.videos)]))
assert clip(None).refs == [None, None]

# the plain dict of another pack, with and without the numbers; numbers that do not fit are refused
assert R.count(R.latents(dict(less))) == R.count(less)
assert R.count(R.latents({k: v for k, v in less.items() if k != "ref_keep"})) == R.count(whole)
for wrong in ([5, 2], [2, 2], [-1, 0], [10 ** 6], []):
    broken = R.latents({**less, "ref_keep": [torch.tensor(wrong, dtype=torch.int64), None, None]})
    assert refused(lambda: R.ready(broken, None, "cpu")), wrong

# the time estimate
N._media = lambda graph, at, name: (1024, 1024, 1, None, None)
graph = {"1": {"class_type": "LoadImage", "inputs": {"image": "a"}},
         "2": {"class_type": "MAGI2HomeReferences", "inputs": {"refs.ref_1": ["1", 0], "refs.ref_2": ["1", 0]}},
         "3": {"class_type": "MAGI2HomeEncodeReferences", "inputs": {"references": ["2", 0], "image_scale": 1., "video_scale": 1.}}}
assert N._references(graph, "3")["tokens"] == 8192
graph["2"]["inputs"].update(detail="leave out what looks alike", leave_out=.25)
assert N._references(graph, "3")["tokens"] == 6144
graph["3"]["inputs"].update(detail="leave out what looks alike", leave_out=.5)
assert N._references(graph, "3")["tokens"] == 4096
print("OK: leave out what looks alike")
