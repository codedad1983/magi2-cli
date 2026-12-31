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
    from engine import give_back                                   # what the last clip left on the card goes first, and the picture stays whole
    gave, was = [], give_back.let_go
    give_back.let_go = lambda device: gave.append(device) or len(gave) == 1
    calls[:], told = [None], []
    images, said = F.decode(vae, z, say=told.append)
    assert torch.equal(images, usual) and not said and not told and gave == [vae.device], (said, told, gave)
    give_back.let_go = was
    F.stream = lambda model, z: (_ for _ in ()).throw(torch.cuda.OutOfMemoryError("out of memory"))
    try: F.decode(vae, z, say=told.append); raise SystemExit("no error")
    except F.DecodeError as e: assert "Run again" in str(e)
    F.stream = lambda model, z: (_ for _ in ()).throw(ValueError("something else"))
    try: F.decode(vae, z); raise SystemExit("no error")
    except ValueError: pass
    F.stream, F._free_ram = real, lambda: 1e6
    images, said = F.decode(vae, z)
    assert images.dtype == torch.float16 and (images.float() - usual).abs().max() < 1e-3 and "16 bits" in said
    from engine import fast_vae as V                                # the faster way comes back after a full card, not after any other error
    V.failed(RuntimeError("CUDA driver error 2 in launch")); assert not V._broken
    V.failed(RuntimeError("cuDNN error 9 in execute")); assert V._broken; V._broken.clear()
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
    # the network between the layers of the VAE: any grouping in time gives the same, a frame never sees a later one, and every ratio gives the right size
    import tempfile
    from safetensors.torch import save_file
    with tempfile.TemporaryDirectory() as d:
        path, net = os.path.join(d, "between.safetensors"), U.Between(64, 32, 2, 2, 24, 2, 32)
        for v in net.parameters(): v.copy_(torch.randn_like(v) * .1)
        save_file({k: v.contiguous() for k, v in net.state_dict().items()}, path)
        assert U.look(path) == ("between", "") and U.has_layers(vae) and not U.has_layers(N(first_stage_model=None))
        own, y, keep = U.load(path)[0], torch.randn(7, 64, 6, 8), {}
        whole = own(y, 1.5, 9, 12, {})
        assert whole.shape == (7, 32, 9, 12) and torch.allclose(torch.cat([own(some, 1.5, 9, 12, keep) for some in (y[:1], y[1:3], y[3:])]), whole, atol=1e-4)
        ask = U.by_layers(path, vae, torch.device("cpu"))
        a, later = ask(clean, 18, 24), clean.clone(); later[:, 2:] += 1
        b = ask(later, 18, 24)
        assert a.shape == (48, 4, 18, 24) and a.isfinite().all() and torch.equal(a[:, :2], b[:, :2]) and not torch.allclose(a[:, 2:], b[:, 2:]), a.shape
        assert ask(clean, 15, 20).shape == (48, 4, 15, 20)
        # each shot by itself: nothing of one shows through the next one, and a clip of one shot keeps its bits
        shot = lambda n: torch.randn(48, 1, 12, 16) + .5 * torch.randn(48, n, 12, 16)
        one, two, other = shot(5), shot(5), shot(5); three = torch.cat([one, two, shot(4)], 1); mixed = torch.cat([one, (one[:, -1:] + two[:, :1]) / 2, two], 1)
        slow = torch.cat([one[:, -1:] * (1 - q) + two[:, :1] * q for q in torch.linspace(0, 1, 9)], 1)
        assert U.shots(three) == [0, 5, 10] and U.shots(mixed) == [0, 5, 6], "a latent frame that holds both shots stays alone"
        assert all(U.shots(q) == [0] for q in (one, slow, torch.cat([one, shot(1), one], 1)[:, :6], three[:, 4:8], one[:, :1], one[:, :2], one[:, :3], one[:, :, :1, :1], torch.zeros(48, 9, 4, 4))), "a dissolve, short clips, nothing at all"
        both, changed, alone = (ask(torch.cat(q, 1), 18, 24) for q in ((one, two), (other, two), (one,)))
        assert torch.equal(both[:, 5:], changed[:, 5:]) and torch.equal(both[:, :5], alone) and not torch.allclose(both[:, :5], changed[:, :5]), "a shot depends on itself alone"
        os.environ["MAGI2_UPSCALE_CUT_RESET"] = "0"; before, still = ask(torch.cat((one, two), 1), 18, 24), ask(one, 18, 24); del os.environ["MAGI2_UPSCALE_CUT_RESET"]
        assert torch.equal(still, alone) and torch.equal(before[:, :5], both[:, :5]) and not torch.allclose(before[:, 5:], both[:, 5:])
        save_file({**{k: v.contiguous() for k, v in net.state_dict().items()}, "deep": torch.tensor(2)}, path); deeper = ask(clean, 18, 24)
        assert deeper.shape == a.shape and deeper.isfinite().all() and not torch.allclose(deeper, a), "two more blocks of the decoder"
        grown = U.Between(64, 32, 2, 2, 24, 2, 32, (12, 16, 2), (8, 12, 1))
        for v in grown.parameters(): v.copy_(torch.randn_like(v) * .1)
        same = grown.state_dict(); same.update(net.state_dict()); save_file({**{k: v.contiguous() for k, v in same.items()}, "deep": torch.tensor(0)}, path); more = ask(clean, 18, 24)
        own, keep = U.load(path)[0], {}
        whole = own(y, 1.5, 9, 12, {})
        assert own.draw is not None and own.read is not None and torch.allclose(torch.cat([own(some, 1.5, 9, 12, keep) for some in (y[:1], y[1:3], y[3:])]), whole, atol=1e-4) and not torch.allclose(more, a), "the thin steps"
        for k in same:
            if k in ("draw.out.weight", "draw.out.bias", "read.out.weight", "read.out.bias"): same[k] = torch.zeros_like(same[k])
        save_file({k: v.contiguous() for k, v in same.items()}, path); assert torch.allclose(ask(clean, 18, 24), a, atol=1e-5), "untrained they add nothing"
        s = X.Small(X.Choice(2, .75, vae, network=path), 2, 4, 384, 288, [1., .9, .8, .5, 0.], torch.device("cpu"), 4)
        assert s.way == "in the latents, between.safetensors" and s.finish(torch.randn(48, 4, *s.grid[1:])).shape == (48, 4, 18, 24)
        from engine import settings
        crisp = os.path.join(os.path.dirname(path), "crisp.safetensors"); save_file({"upscaler." + k: v.contiguous() for k, v in U.Resizer().state_dict().items()}, crisp)
        half, U.by_network.__defaults__ = U.by_network.__defaults__, (U.by_network.__defaults__[0], torch.float32)
        mixed = lambda net, detail, crisp=crisp: X.Small(X.Choice(2, .75, vae, network=net, detail=detail, crisp=crisp), 2, 4, 384, 272, [1., .9, .8, .5, 0.], torch.device("cpu"), 4)     # 272: the enlarged clip is cut at the bottom
        settings.told(); z = torch.randn(48, 4, *mixed(path, 0.).grid[1:]); own, v1, some = mixed(path, 0.).finish(z), mixed(crisp, 0.).finish(z), mixed(path, .3)
        assert not settings.told() and torch.equal(own, X.Small(X.Choice(2, .75, vae, network=path), 2, 4, 384, 272, [1., .9, .8, .5, 0.], torch.device("cpu"), 4).finish(z)) and torch.equal(mixed(path, 1.).finish(z), v1)
        assert torch.allclose(some.finish(z), .7 * own + .3 * v1, atol=1e-5) and some.way.endswith(", detail 0.3") and not torch.allclose(own, v1, atol=.1)
        assert torch.equal(mixed(path, .3, None).finish(z), own) and "is missing" in " ".join(settings.told())
        assert torch.equal(mixed(crisp, .3).finish(z), v1) and "changes nothing" in " ".join(settings.told()); U.by_network.__defaults__ = half
        meta = lambda text: save_file({k: v.contiguous() for k, v in net.state_dict().items()}, path, {"scales": text} if text else None)
        for text, scale, said in ((None, .75, False), (None, .5, False), (None, .9, True), ("0.4-0.95", .9, False), ("0.4-0.95", .3, True), ("what", .3, False)):
            meta(text); settings.told(); one = X.Small(X.Choice(2, scale, vae, network=path), 2, 4, 768, 576, [1., .9, .8, .5, 0.], torch.device("cpu"), 4)
            assert one.network and ("was trained for scale" in " ".join(settings.told())) == said, (text, scale)
        other = X.Small(X.Choice(2, .75, N(first_stage_model=None), network=path), 2, 4, 384, 288, [1., .9, .8, .5, 0.], torch.device("cpu"), 4)
        assert other.network is None and other.way == "through the pictures", "a VAE without these layers: pixels, with a note"
print("the same bits as ComfyUI's decoding; tiles, a full card and little RAM work")
