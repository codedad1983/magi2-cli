"""Decoding piece by piece: the same bits as ComfyUI's own decoding, tiles that fit together, and smaller tiles when the memory runs out.
python tests/test_frames.py COMFYUI (a folder), without a card"""
import os, sys
from types import SimpleNamespace as N
sys.path[:0] = [sys.argv[1], os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")]
import comfy.cli_args
comfy.cli_args.args.cpu = True
import torch
from comfy import model_management as mm
from comfy.ldm.wan.vae2_2 import WanVAE
from engine import frames as F

for size in (17, 23, 32, 40, 45, 80, 120):
    for parts in range(1, 12):
        if parts > 1 and F.spans(size, parts)[0][1] < F.LEAST: break
        s = F.spans(size, parts)
        total = torch.zeros(size * 16)
        for i, (a, b) in enumerate(s): total[a * 16:b * 16] += F.ramp(s, i, 16)
        assert s[0][0] == 0 and s[-1][1] == size and (total - 1).abs().max() < 1e-5, (size, parts, s, (total - 1).abs().max())
way = F.layouts(45, 80)
assert way[0] == (1, 1) and F.area(45, 80, way[-1]) <= F.LEAST ** 2 and all(F.area(45, 80, a) > F.area(45, 80, b) for a, b in zip(way, way[1:])), way

torch.manual_seed(1)
with torch.inference_mode():
    model = WanVAE(dim=16, dec_dim=16, z_dim=48, dim_mult=[1, 2, 4, 4], num_res_blocks=2, attn_scales=[], temperal_downsample=[False, True, True]).eval()
    for p in model.parameters(): p.copy_(torch.randn_like(p) * .05)
    calls = []
    patcher = N(get_free_memory=lambda d: free)
    mm.load_models_gpu = lambda *a, **k: None
    vae = N(first_stage_model=model, vae_dtype=torch.float32, device=torch.device("cpu"), patcher=patcher, disable_offload=False, vae_output_dtype=lambda: torch.float32, throw_exception_if_invalid=lambda: None,
            process_output=lambda x: x.add_(1.).div_(2.).clamp_(0., 1.))
    z = torch.randn(1, 48, 4, 24, 30)
    usual = vae.process_output(model.decode(z).clone())[0].permute(1, 2, 3, 0)
    free, bar = 1e15, []
    images, said = F.decode(vae, z, progress=lambda *p: bar.append(p))
    assert torch.equal(images, usual) and images.shape == (13, 384, 480, 3) and not said and bar == [(i, 4) for i in (1, 2, 3, 4)], (images.shape, said, bar)
    free = 0
    images, said = F.decode(vae, z)
    assert images.shape == usual.shape and images.isfinite().all() and "pieces" in said and images.min() >= 0 and images.max() <= 1
    print(said, "difference to the whole picture:", round((images - usual).abs().mean().item(), 4))
    free, real, told = 1e15, F.stream, []                          # the memory runs out in the third latent frame, twice
    def full(model, z):
        for i, x in enumerate(real(model, z)):
            if i == 2 and len(calls) < 2: calls.append(1); raise torch.cuda.OutOfMemoryError("out of memory")
            yield x
    F.stream = full
    images, said = F.decode(vae, z, say=told.append)
    assert len(told) == 2 and "pieces" in said and images.isfinite().all(), (told, said)
    F.stream = lambda model, z: (_ for _ in ()).throw(torch.cuda.OutOfMemoryError("out of memory"))
    try: F.decode(vae, z, say=told.append); raise SystemExit("no error")
    except F.DecodeError as e: assert "Run again" in str(e)
    F.stream = lambda model, z: (_ for _ in ()).throw(ValueError("something else"))
    try: F.decode(vae, z); raise SystemExit("no error")
    except ValueError: pass
    F.stream, F._free_ram = real, lambda: 1e6
    images, said = F.decode(vae, z)
    assert images.dtype == torch.float16 and (images.float() - usual).abs().max() < 1e-3 and "16 bits" in said
    # the change of size in Small Steps: on the card, latent frame after latent frame, the same as through RAM
    from engine import small as X
    vae.process_input = lambda x: x * 2. - 1.
    vae.encode = lambda x: model.encode(vae.process_input(x.movedim(-1, 0)[None]))
    F._free_ram, free, ways, clean = (lambda: 1e15), 1e15, [], torch.randn(48, 4, 12, 16)
    whole = X._on_card
    X._on_card = lambda *a: ways.append(whole(*a)) or ways[-1]
    a = X.by_vae(vae, torch.device("cpu"))(clean, 18, 24)
    free = 0
    b = X.by_vae(vae, torch.device("cpu"))(clean, 18, 24)
    assert ways[0] is not None and ways[1] is None and a.shape == (48, 4, 18, 24)
    free = 1e15; ways.clear()
    X._on_card = lambda *a: None
    b = X.by_vae(vae, torch.device("cpu"))(clean, 18, 24)
    assert (a - b).abs().max() < 1e-4 * b.abs().max(), (a - b).abs().max()
    # a network for the pictures: untrained it is the plain filter, and it gives the same latent frame after latent frame as in groups of 8
    from engine import upscale as U
    net = U.Pictures(16, 2, 1).eval()
    c = X.by_vae(vae, torch.device("cpu"), load=lambda: net)(clean, 18, 24)
    assert (c - b).abs().max() < 1e-4 * b.abs().max(), (c - b).abs().max()
    for p in net.parameters(): p.copy_(torch.randn_like(p) * .1)
    c = X.by_vae(vae, torch.device("cpu"), load=lambda: net)(clean, 18, 24)
    X._on_card = lambda *a: ways.append(whole(*a)) or ways[-1]
    d = X.by_vae(vae, torch.device("cpu"), load=lambda: net)(clean, 18, 24)
    assert ways[0] is not None and (c - d).abs().max() < 1e-3 * c.abs().max() and (c - b).abs().max() > .05 * b.abs().max(), ((c - d).abs().max(), (c - b).abs().max())
    X._on_card, real, tries = lambda *a: None, U.Pictures.forward, []                             # a full card: fewer pictures at once, then the plain filter
    def full(self, p, *a, **k):
        tries.append(len(p))
        if len(p) > most: raise torch.cuda.OutOfMemoryError("out of memory")
        return real(self, p, *a, **k)
    U.Pictures.forward, mm.get_free_memory = full, lambda *a, **k: 1e15
    most = 1; d = X.by_vae(vae, torch.device("cpu"), load=lambda: net)(clean, 18, 24)
    assert tries[:2] == [8, 1] and (c - d).abs().max() < 1e-3 * c.abs().max(), tries
    most, tries = 0, []; d = X.by_vae(vae, torch.device("cpu"), load=lambda: net)(clean, 18, 24)
    assert tries == [8, 1] and torch.equal(d, b), tries
print("the same bits as ComfyUI's decoding; tiles, a full card and little RAM work")
