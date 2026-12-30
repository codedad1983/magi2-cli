"""The refiner with small made-up weights: against the plain formula with a mask, in pieces, packed and unpacked, frames, several clips. Without a card.
python tests/test_refiner.py [COMFYUI]          with ComfyUI's folder also the node"""
import os, sys, tempfile
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import torch, torch.nn.functional as F
from safetensors.torch import save_file
from engine import refiner as R

# ---- sizes
assert R.larger(896, 512) == (1920, 1088) and R.larger(512, 896) == (1088, 1920) and R.larger(640, 368, True) == (1280, 736)
for w, h in ((640, 368), (1280, 720), (768, 768), (400, 304)):
    a, b = R.larger(w, h); assert a % 16 == b % 16 == 0 and abs(a / w - 2.125) < .05 and abs(b / h - 2.125) < .05, (w, h, a, b)
keep, add = R.levels(); assert abs(keep - .839) < .001 and abs(add - .544) < .001, (keep, add)
assert R.levels(999)[0] == 0
x = torch.randn(48, 5, 8, 14); big = R.start(x, 480, 272, 7); assert big.shape == (48, 9, 17, 30) and torch.equal(big, R.start(x, 480, 272, 7)) and not torch.equal(big, R.start(x, 480, 272, 8))
assert torch.allclose(R.start(x, 480, 272, 7, 1)[:, ::8, ::16, ::29], x[:, ::4, ::7, ::13], atol=.2)
split = lambda text, add_special_tokens: {"input_ids": [text]}
assert R.words(split, "A cat 猫咪 runs") == ["A cat ", "猫", "咪", " runs"] and R.words(split, "") == [" "]

# ---- a small model
R.LAYERS, R.WIDTH, R.HEADS, R.SHARED, R.MIXED = 3, 512, 4, 2, (0, 2)
torch.manual_seed(1); folder, HIDDEN = Path(tempfile.mkdtemp()), 300
shapes = {"attention.linear_qkv": (R.WIDTH + 2 * R.SHARED * 128, R.WIDTH), "attention.linear_g": (R.HEADS, R.WIDTH), "attention.linear_proj": (R.WIDTH, R.WIDTH), "mlp.up_gate_proj": (2 * HIDDEN, R.WIDTH), "mlp.down_proj": (R.WIDTH, HIDDEN)}
plain, packed, low = {}, {}, {}
for i in range(R.LAYERS):
    kinds = 3 if i in R.MIXED else 1
    for name, (rows, wide) in shapes.items():
        key = f"block.layers.{i}.{name}"
        w = plain[key + ".weight"] = (torch.randn(rows * kinds, wide) / wide ** .5).bfloat16()
        turned = (F.pad(w.float(), (0, -wide % 256)).view(-1, 256) @ R._turned("cpu")).view(len(w), -1, 64)
        s = packed[key + R.SCALE] = (turned.abs().amax(-1) / 127).half()
        packed[key + ".weight"] = (turned / s[..., None].float()).round().clamp(-127, 127).to(torch.int8).flatten(1)
        low[key + ".lora_A.student_low"], low[key + ".lora_B.student_low"] = torch.randn(kinds, 8, wide) * .05, torch.randn(kinds, rows, 8) * .05
    for name in R.NORMS:
        plain[f"block.layers.{i}.{name}.weight"] = packed[f"block.layers.{i}.{name}.weight"] = torch.randn((128 if name[-6:] in ("q_norm", "k_norm") else R.WIDTH) * kinds) * .1
ends = {"pre_adapter.video_embedder.weight": torch.randn(R.WIDTH, 48) * .1, "pre_adapter.video_embedder.bias": torch.randn(R.WIDTH) * .1, "pre_adapter.text_embedder.weight": torch.randn(R.WIDTH, 5120) * .02,
        "pre_adapter.text_embedder.bias": torch.randn(R.WIDTH) * .1, "pre_adapter.rope.bands": 1 / 10000 ** (torch.arange(16) / 16), "post_adapter.final_norm_video.weight": torch.randn(R.WIDTH) * .1, "post_adapter.final_linear_video.weight": torch.randn(48, R.WIDTH) * .05}
save_file({**plain, **ends}, folder / "magi2_refiner_bf16.safetensors"); save_file({**packed, **ends}, folder / "magi2_refiner_int8_convrot.safetensors"); torch.save(low, folder / "adapters.pt")
weights = R.Weights(folder / "magi2_refiner_bf16.safetensors", folder / "adapters.pt")


def formula(x, text):
    """The whole clip at once, one layer after the other, with a mask for what a token may see."""
    c, t, h, w = x.shape
    at = torch.stack(torch.meshgrid(torch.arange(t), torch.arange(h), torch.arange(w), indexing="ij"), -1).view(-1, 3)
    n, m = len(at), len(text)
    block = at // torch.tensor([8, 4, 4])
    see = torch.ones(n + m, n + m, dtype=torch.bool); see[:n, :n] = ((block[:, None] - block[None]).abs() <= 2).all(-1)
    angle = torch.cat([((at - torch.tensor([0, (h - 1) / 2, (w - 1) / 2]))[:, :, None] * ends["pre_adapter.rope.bands"]).flatten(1), torch.zeros(m, 48)])
    kind = torch.tensor([0] * n + [2] * m)
    rms = lambda x, s: x / (x.square().mean(-1, keepdim=True) + 1e-6).sqrt() * (s + 1)

    def rope(x):
        a, b = x[..., :48], x[..., 48:96]
        return torch.cat((a * angle.cos()[:, None] - b * angle.sin()[:, None], a * angle.sin()[:, None] + b * angle.cos()[:, None], x[..., 96:]), -1)
    y = torch.cat((F.linear(x.flatten(1).T, ends["pre_adapter.video_embedder.weight"], ends["pre_adapter.video_embedder.bias"]), F.linear(text, ends["pre_adapter.text_embedder.weight"], ends["pre_adapter.text_embedder.bias"])))
    for i in range(R.LAYERS):
        kinds = 3 if i in R.MIXED else 1
        pick = kind if kinds == 3 else torch.zeros_like(kind)
        matrix = lambda name: (plain[f"block.layers.{i}.{name}.weight"].float().view(kinds, *shapes[name]) + low[f"block.layers.{i}.{name}.lora_B.student_low"] @ low[f"block.layers.{i}.{name}.lora_A.student_low"]).bfloat16().float()

        def use(name, x):
            out = matrix(name) @ x.T                                 # [kinds, rows, tokens]
            return out[pick, :, torch.arange(n + m)]
        scale = lambda name: plain[f"block.layers.{i}.{name}.weight"].view(kinds, -1)[pick]
        z = rms(y, scale("attention.pre_norm"))
        q, k, v = use("attention.linear_qkv", z).split((R.WIDTH, R.SHARED * 128, R.SHARED * 128), -1)
        q, k = rope(rms(q.view(n + m, -1, 128), scale("attention.q_norm")[:, None])), rope(rms(k.view(n + m, -1, 128), scale("attention.k_norm")[:, None]))
        k, v = (x.view(n + m, -1, 128).repeat_interleave(R.HEADS // R.SHARED, 1) for x in (k, v))
        a = (torch.einsum("qhd,khd->hqk", q, k) / 128 ** .5).masked_fill(~see, -torch.inf).softmax(-1)
        y = y + use("attention.linear_proj", (torch.einsum("hqk,khd->qhd", a, v) * use("attention.linear_g", z).sigmoid()[..., None]).flatten(1))
        gate, line = use("mlp.up_gate_proj", rms(y, scale("mlp.pre_norm"))).view(n + m, -1, 2).unbind(-1)
        gate = gate.clamp(max=7); y = y + use("mlp.down_proj", gate * (1.702 * gate).sigmoid() * (line.clamp(-7, 7) + 1))
    return F.linear(rms(y[:n], ends["post_adapter.final_norm_video.weight"]), ends["post_adapter.final_linear_video.weight"]).T.view(c, t, h, w)


far = lambda a, b: ((a - b).norm() / b.norm()).item()
text = torch.randn(9, 5120)
for size in ((1, 6, 9), (9, 9, 22), (33, 5, 7)):                   # a still; borders that cut blocks; a clip longer than one window
    x = torch.randn(48, *size)
    way = (("cpu", torch.float32), "cpu", 32, 16384); one = R.predict(x, text, weights, "cpu", way); truth = formula(x, text)
    assert one.shape == x.shape and far(one, truth) < .02, (size, far(one, truth))
    small = R.predict(x, text, weights, "cpu", (("cpu", torch.float32), "cpu", 1, 64)); assert far(small, one) < 1e-3, (size, far(small, one))
    print(size, "against the formula:", f"{far(one, truth):.4f}, in small pieces against one pass: {far(small, one):.1e}")
int8 = R.predict(x, text, R.Weights(folder / "magi2_refiner_int8_convrot.safetensors", folder / "adapters.pt"), "cpu", way); assert far(int8, one) < .05, far(int8, one)
bare = R.predict(x, text, R.Weights(folder / "magi2_refiner_bf16.safetensors", None), "cpu", way); assert far(bare, one) > .1, "the LoRA does nothing"
print(f"INT8 against BF16: {far(int8, one):.4f}, without the LoRA: {far(bare, one):.2f}")

# ---- the way for a card
R.WIDTH, R.SHARED, clip = 4096, 8, (33 * 68 * 120, 68 * 120)
where = lambda way: (way[0][0], way[1])
kinds = {gb: where(R.ways(*clip, gb * 1e9)[0]) for gb in (31, 23, 15, 11, 9.5, 7.2, 5)}; print("5 s at 1920 x 1088:", kinds)
assert R.ways(*clip, R.most(torch.empty(48, 17, 1, 1), 1920, 1088))[0] == (("card", torch.float32), "card", 32, 16384) and kinds[31] == kinds[23] == ("card", "card") and kinds[7.2] == ("cpu", "card") and kinds[5] == ("cpu", "cpu") and R.ways(*clip, 0) == [(("cpu", torch.float32), "cpu", 2, 2048)]

# ---- long clips in parts
plane = 68 * 120
for length in (1, 33, 41, 63, 65, 95, 129, 189, 375, 749):
    for gb, ram in ((31, 100), (23, 20), (15, 20), (11, 60), (7, 20), (5, 8)):
        for most in (0, 30, 64):
            spans = R.parts(length, plane, gb * 1e9, ram * 1e9, most); share = torch.zeros(length)
            for (a, b), w in zip(spans, R.shares(spans)): share[a:b] += w
            assert torch.allclose(share, torch.ones(length)) and spans[0][0] == 0 and spans[-1][1] == length and all(a % 8 == 0 for a, _ in spans), (length, gb, ram, most, spans)
            assert all(a < c < b < d and b - c == 16 for (a, b), (c, d) in zip(spans, spans[1:])) and all(b <= e for (_, b), (e, _) in zip(spans, spans[2:])), (length, gb, most, spans)
print("30 s at 1920 x 1088:", {gb: R.parts(189, plane, gb * 1e9, 20e9) for gb in (31, 23, 15, 7)})
R.WIDTH, R.SHARED = 512, 2

# ---- parts of a clip against the clip in one
R.LEAST = 16; x = torch.randn(48, 25, 4, 7); whole = R.refine(x, text, weights, 64, 48, 1, "cpu", most=0); some = []
cut = R.refine(x, text, weights, 64, 48, 1, "cpu", most=24, progress=lambda done, total: some.append((done, total))); R.LEAST = 40
assert some[-1] == (15, 15) and 0 < far(cut, whole) < .3, (some[-1], far(cut, whole))
print(f"in five parts against one, with random weights: {far(cut, whole):.4f}")

# ---- wrong files, stopping
for path, lora, says in ((folder / "magi2_refiner_bf16.safetensors", folder / "wrong.pt", "not the LoRA"), (folder / "wrong.safetensors", None, "not the refiner")):
    torch.save({"a": torch.zeros(1)}, folder / "wrong.pt"); save_file({"a": torch.zeros(1)}, folder / "wrong.safetensors")
    try: R.Weights(path, lora); raise SystemExit("a wrong file was taken")
    except R.RefinerError as e: assert says in str(e), e
class Stop(Exception): pass
def stop(calls=[]):
    calls.append(1)
    if len(calls) > 20: raise Stop
try: R.refine(torch.randn(48, 3, 4, 7), text, weights, 224, 128, 1, "cpu", check=stop); raise SystemExit("it did not stop")
except Stop: pass

# ---- the frames that Decode removes, and the sound
from engine.alisson import Samples
if len(sys.argv) > 1:
    root = HERE.parent
    comfy = str(Path(sys.argv[1]).resolve()); os.chdir(comfy); sys.path.insert(0, comfy); sys.argv = ["main.py", "--cpu"]
    import comfy.options; comfy.options.enable_args_parsing()
    import importlib, types; pack = types.ModuleType("magi2_pack"); pack.__path__ = [str(root)]; sys.modules["magi2_pack"] = pack
    node = importlib.import_module("magi2_pack.refiner_node"); X = importlib.import_module("magi2_pack.engine.refiner"); S = importlib.import_module("magi2_pack.engine.alisson")
    for name in ("LAYERS", "WIDTH", "HEADS", "SHARED", "MIXED"): setattr(X, name, getattr(R, name))
    node._model, node._lora = lambda name: str(folder / "magi2_refiner_int8_convrot.safetensors"), lambda: str(folder / "adapters.pt")
    asked = []; node.encode_prompts = lambda encoder, prompts, node_id: asked.append(prompts) or [torch.randn(4, 5120) for _ in prompts]
    given = [[]]; import magi2_pack.engine.give_back as G; G.give_back = lambda session=None: given[0].append(1)
    import magi2_pack.engine.settings as settings
    make = lambda t, fps, **k: S.Samples.of(torch.randn(48, t, 4, 7), torch.randn(20, 64), fps, **k)
    words = S.Text.of([[torch.randn(1, 5, 5120), {}]], ["A fox"])
    tool = node.MAGI2HomeRefiner(); wait = dict(refiner=["auto"], size=["about 2.1 times"], seed=[42])
    clips = [make(3, 12.5, still=2, lead=1), make(5, 25., still=2), make(1, 12.5, still=0)]
    class Tokenizer:
        def __init__(self, **k): self.tokenizer = lambda text, add_special_tokens: {"input_ids": [1, 2]}
    text_module = importlib.import_module("magi2_pack.engine.text"); text_module._qwen = lambda: [types.SimpleNamespace(Qwen35Tokenizer=Tokenizer)]
    free = 100.; settings.free_ram_gb = lambda: free
    out, = tool.refine(clips, [words], **wait)
    assert [tuple(c[0].shape) for c in out] == [(48, 5, 8, 15), (48, 9, 8, 15), (48, 1, 8, 15)] and [c[2] for c in out] == [25., 50., 12.5], [c[0].shape for c in out]
    assert [(c.still, c.lead) for c in out] == [(3, 2), (3, 0), (0, 0)] and all(torch.equal(a[1], b[1]) for a, b in zip(out, clips)) and asked == [[[1, 2]]] and not given[0]
    free = 1.; again, = tool.refine(clips, [words], **wait); assert given[0] and len(asked) == 1 and all(torch.equal(a[0], b[0]) for a, b in zip(out, again))        # a second run: RAM given back, no second encoding, the same clips
    alone, = tool.refine([clips[0]], [words], **wait); assert torch.equal(alone[0][0], out[0][0])
    theirs = dict(video_lat=clips[0][0], audio_lat=clips[0][1], fps=12.5); one, = tool.refine([theirs], [words], **wait); assert torch.equal(one[0][0], out[0][0]) and one[0].still == 0
    same, = tool.refine([clips[0]], [words], **{**wait, "size": ["same size"]}); assert tuple(same[0][0].shape) == (48, 5, 4, 7) and same[0][2] == 25.
    L = importlib.import_module("magi2_pack.engine.latent_file"); fresh = L.together([clips[0]]); L.write(fresh, str(folder / "saved.latent"))      # from 'Save Latent'
    kept, saved = (tool.refine([x], [words], **wait)[0][0] for x in (fresh, L.read(str(folder / "saved.latent"))))
    assert torch.equal(kept[0], saved[0]) and torch.equal(kept[1], saved[1]) and (saved[2], saved.still, saved.lead) == (25., 3, 2)
    print("node: several clips, frames, a second run with little RAM: all right")
print("all right")
