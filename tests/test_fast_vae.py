"""The faster Wan 2.2 VAE against ComfyUI's own: nearly the same pictures and latents, with 8 and with 16 bits, in one piece and in tiles, and ComfyUI's own way after an error.
python tests/test_fast_vae.py COMFYUI (a folder) [wan2.2_vae.safetensors]. Needs a card; without the file it takes random weights"""
import os, sys
from types import SimpleNamespace as N
sys.path[:0] = [sys.argv[1], os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")]
file, sys.argv = next(iter(sys.argv[2:]), None), sys.argv[:1]
import torch
if not torch.cuda.is_available(): print("skipped: no card"); raise SystemExit
from comfy import model_management as mm
from comfy.ldm.wan.vae2_2 import WanVAE
from engine import fast_vae as V, frames as F, small as X
card, db = torch.device("cuda"), lambda a, b: 10 * torch.log10(a.float().var() / (a.float() - b.float()).pow(2).mean()).item()
torch.manual_seed(1)
with torch.inference_mode():
    if file:
        from comfy import sd, utils
        vae = sd.VAE(sd=utils.load_torch_file(file)); z = vae.encode(torch.nn.functional.interpolate(torch.rand(1, 3, 4, 9, 14), size=(13, 272, 432), mode="trilinear")[0].permute(1, 2, 3, 0))
    else:
        model = WanVAE(dim=160, dec_dim=256, z_dim=48, dim_mult=[1, 2, 4, 4], num_res_blocks=2, attn_scales=[], temperal_downsample=[False, True, True]).eval()
        for name, p in model.named_parameters(): p.copy_(torch.ones_like(p) if "gamma" in name else torch.randn_like(p) / max(1, p[0].numel()) ** .5)
        model = model.to(card, torch.bfloat16)
        vae = N(first_stage_model=model, vae_dtype=torch.bfloat16, device=card, patcher=N(get_free_memory=mm.get_free_memory), disable_offload=False, vae_output_dtype=lambda: torch.float32, throw_exception_if_invalid=lambda: None,
                process_output=lambda x: x.add_(1.).div_(2.).clamp_(0., 1.), process_input=lambda x: x * 2. - 1.)
        vae.encode = lambda x: model.encode(vae.process_input(x.movedim(-1, 0)[None]).to(card, torch.bfloat16)).float().cpu()
        mm.load_models_gpu, z = lambda *a, **k: None, torch.randn(1, 48, 4, 17, 27)
    os.environ.pop("MAGI2_FAST_VAE", None); assert not V.of(vae), "without a setting: ComfyUI's own way"
    with V.way("same as before"): assert not V.of(vae)
    with V.way("auto"): assert V.of(vae) == (torch.cuda.get_device_capability(card) >= (12, 0))
    os.environ["MAGI2_FAST_VAE"] = "1"
    if not V.of(vae): print("skipped: this card keeps ComfyUI's own way"); raise SystemExit
    least, off = 35 if file else 25, lambda yes: os.environ.update(MAGI2_FAST_VAE="0" if yes else "1")
    off(True); usual, _ = F.decode(vae, z); read = F.encode(vae, usual); off(False)
    fast, said = F.decode(vae, z); got = F.encode(vae, usual)
    print(f"decoding {db(usual, fast):.1f} dB, encoding {db(read, got):.1f} dB")
    assert fast.shape == usual.shape and got.shape == read.shape and not said and db(usual, fast) > least and db(read, got) > (28 if file else 20)       # of latents: far fewer numbers, each stands for many dots
    can = V.tools(card)[0].able; had = dict(can); can["fp8"] = False
    print(f"16 bits only: {db(usual, F.decode(vae, z)[0]):.1f} dB"); assert db(usual, F.decode(vae, z)[0]) > least
    can.update(had); decoder = V.Decoder(vae.first_stage_model, card)
    assert db(fast, torch.cat([x.cpu() for x in decoder.stream(z, at_once=2)])) > least, "two latent frames at once"
    clean = torch.randn(48, 4, 18, 24) if not file else z[0, :, :, :16, :24].float().cpu()
    whole = X._on_card
    a = whole(vae, clean, 24, 36, lambda: None); assert V.of(vae), "it went back to ComfyUI's own way"
    X._on_card = lambda *a: None
    b = X.by_vae(vae, card)(clean, 24, 36)
    print(f"Small Steps, on the card against through RAM: {db(b, a):.1f} dB"); assert a.shape == (48, 4, 24, 36) and db(b, a) > least
    real = V.Decoder._piece                                                                   # an error in the middle: ComfyUI's own way, the same bits
    V.Decoder._piece = lambda self, z: (_ for _ in ()).throw(RuntimeError("made up"))
    again, _ = F.decode(vae, z); V.Decoder._piece = real
    assert torch.equal(again, usual) and not V.of(vae)
    V._broken.clear(); full, tries = F._tiles, []                                                    # a full card: tiles
    def _tiles(vae, z, out, layout, *a):
        tries.append(layout)
        if len(tries) < 2: raise torch.cuda.OutOfMemoryError("made up")
        return full(vae, z, out, layout, *a)
    stops = iter([None, 1])                                                                          # Stop in the middle: the card gets everything back
    def stop():
        if next(stops, 1): raise mm.InterruptProcessingException()
    mm.soft_empty_cache(); free = mm.get_free_memory(card)
    try: F.decode(vae, z, check=stop); raise SystemExit("no Stop")
    except mm.InterruptProcessingException: pass
    left = (free - mm.get_free_memory(card)) / 1e6; print(f"after Stop, {left:.0f} MB more of the card are in use"); assert V.tools(card)[0].work is None and left < 100
    F._tiles = _tiles
    pieces, said = F.decode(vae, z.repeat(1, 1, 1, 2, 2))
    assert len(tries) == 2 and "pieces" in said and pieces.isfinite().all() and 0 <= pieces.min() and pieces.max() <= 1.001 and V.of(vae) and V.tools(card)[0].work is None, (tries, said)
print("the faster VAE gives what ComfyUI's own gives; an error and a full card are no problem")
