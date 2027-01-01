"""The first steps of a clip at a smaller size, the others at its own. The model decides early what happens and where, and that needs fewer pixels.

After the last small step, the model's clean idea of the clip is enlarged. The clip's own noise is put on it, as much as the next step expects, and the clip goes on.
All sizes start from the same noise: a small one is made of its coarsest waves. There can be several small sizes in a row. The sound has one size and goes through all steps untouched."""
import logging
import math
import os
import time
from dataclasses import dataclass, field, replace

import torch
import torch.nn.functional as F

from .download import CRISP
from .layout import SHIFT, SOUND_SHIFT
from .settings import changed, not_tested, note
from .steps import schedule

log = logging.getLogger("MAGI-2 Home")
ROOM = 600                                                            # bytes per large pixel that the network for pictures takes for one picture
BEHIND = 454e3, 150e3                                                 # numbers per latent pixel that the VAE's decoder and encoder keep from the pictures before
TOGETHER = 8                                                          # pictures enlarged at once
# How far the mean of each latent channel of the model's clean idea moves when the width doubles, the same scene and seed: counted from 22 pairs of its own ideas at two sizes
LIGHT = (
    -0.2966, -0.0507, -0.2442, -0.2229, -0.2836, 0.0443, 0.1089, 0.0821, -0.1535, -0.1589, 0.2361, 0.1017,
    0.3892, 0.2529, -0.0598, -0.1219, -0.1121, -0.1537, -0.1999, 0.3749, 0.1335, -0.0599, -0.0627, 0.2585,
    -0.1723, -0.0468, 0.3428, 0.4150, 0.0751, 0.1720, -0.2061, -0.0512, 0.1254, 0.0310, -0.0636, 0.0767,
    -0.1043, -0.0082, -0.1303, -0.0351, 0.1565, 0.1072, 0.1455, -0.1437, 0.3436, -0.0810, -0.1860, -0.0919,
)


@dataclass(frozen=True)
class Choice:
    """What the node says. network: the file of a network that enlarges the latents, see upscale.py. enlarge: another way to change the size, enlarge(clean, h, w), see by_vae(). spare: files of our own networks, for a network that doesn't fit."""
    steps: int
    scale: float
    vae: object = field(compare=False, repr=False)
    enlarge: object = field(default=None, compare=False, repr=False)
    network: str = None
    spare: tuple = field(default=(), compare=False, repr=False)
    detail: float = 0.                                               # the share of our crisp network v1 (its file: crisp) in what the chosen one makes
    crisp: str = field(default=None, compare=False, repr=False)
    light: float = 0.                                                # above 0: how far the mean of every channel goes to where the model has it at the larger size, see lit()


def _spare(choice):
    """The first of our own networks on this PC that can take the place of one that doesn't fit -> (path, kind), or (None, None). None of them makes pictures."""
    from .upscale import has_layers, look
    for path in choice.spare:
        try:
            kind = look(path)[0]
        except Exception as e:                                                                  # a damaged file: the next one
            log.info("%s cannot be used: %s", os.path.basename(path), e)
            continue
        if kind == "latents" or kind == "between" and has_layers(choice.vae):
            return path, kind
    return None, None


def lit(out, clean, grows, light):
    """The enlarged clean idea with light and colour where the model has them at this size. An upscaler, or the way through pixels, shifts the mean of each channel; the model shifts it too, by LIGHT per doubling.
    out, clean: [48, T, H, W], before and after. grows: how many times wider. light: how far from the upscaler's own means (0) to those of the model (1). After few steps 1 is best, after most of them 0.3."""
    mean = lambda x: x.float().mean((1, 2, 3))
    whole = mean(clean).to(out.device) + math.log2(grows) * torch.tensor(LIGHT, device=out.device)
    return out + light * (whole - mean(out)).to(out.dtype)[:, None, None, None]


def size_for(width, height, scale):
    """Width and height of the small steps. The width is rounded to 16, the height up to 16: enlarged by the same factor, the picture then covers the whole clip."""
    w = max(1, math.floor(width * scale / 16 + .5)) * 16
    return min(w, width), min(math.ceil(height * w / width / 16 - 1e-9) * 16, height)


def waves(n, device):
    k, i = torch.arange(n, device=device, dtype=torch.float64)[:, None], torch.arange(n, device=device, dtype=torch.float64)[None]
    m = torch.cos(math.pi * (i + .5) * k / n) * (2 / n) ** .5
    m[0] /= 2 ** .5
    return m


def part_noise(noise, h, w):
    """The coarsest h x w waves of the noise [..., H, W]: also white, with the same strength."""
    H, W = (waves(n, noise.device) for n in noise.shape[-2:])
    there = (H @ noise.double() @ W.T)[..., :h, :w]
    return (waves(h, noise.device).T @ there @ waves(w, noise.device)).to(noise.dtype)


def small_levels(levels, share, shift=SHIFT, sound_shift=SOUND_SHIFT):
    """The noise levels of the small clip at the same places of the schedule. A smaller picture shows more of itself through the same noise, so its shift is smaller by `share`."""
    own = schedule(len(levels) - 1, shift, sound_shift)[0]
    if max(abs(a - b) for a, b in zip(levels, own)) < 1e-6:
        return schedule(len(levels) - 1, shift * share, sound_shift)[0]
    even = [v / (shift - (shift - 1) * v) for v in levels]
    return tuple(shift * share * t / (1 + (shift * share - 1) * t) for t in even)


# ---- pictures

def _decode(vae, latent, check):
    """[48, T, h, w], normalised -> pictures [frames, H, W, 3] from 0 to 1, on the processor."""
    from comfy.latent_formats import Wan22
    from .frames import decode
    return decode(vae, Wan22().process_out(latent.float()[None]), check)[0]


def _encode(vae, pictures):
    from comfy.latent_formats import Wan22
    from .frames import encode
    return Wan22().process_in(encode(vae, pictures).float())[0]


def factor(clean, H, W):
    """How many times larger the width becomes. Some ratios, such as 62 / 47, round to one line too few: those get a hair more."""
    h, w = clean.shape[-2:]
    f = W / w
    return f if int(w * f) == W and int(16 * w * f) == 16 * W and int(16 * h * f) >= 16 * H else f * (1 + 1e-12)


def _grower(clean, H, W, net=None):
    """grow(pictures [n, 3, h, w] from 0 to 1, the one that follows) -> the same at the large size, one group after the other. net: a network for pictures instead of the plain filter, see upscale.py."""
    ratio, keep = factor(clean, H, W), {}

    def grow(x, after=None):
        x = F.interpolate(x, scale_factor=ratio, mode="bicubic") if net is None else net(x, ratio, keep, after)
        return x.clamp(0, 1)[:, :, :H * 16, :W * 16]
    return grow


def _with_next(pieces):
    """Each piece with the first picture of the one after it, or None: a network for pictures looks one ahead."""
    last = None
    for piece in pieces:
        if last is not None:
            yield last, piece[:1][None]
        last = piece
    yield last, None


def _on_card(vae, clean, H, W, check, net=None):
    """The change of size without a way through RAM: every latent frame is decoded, enlarged and encoded before the next one. The same numbers as through RAM.
    None if this is another VAE, or if the card has no room for both halves of it at once."""
    from comfy import model_management as mm
    from comfy.latent_formats import Wan22
    from . import fast_vae
    from .frames import FAST, WORK, fits_here, stream
    z = Wan22().process_out(clean.float()[None])
    if not fits_here(vae, z):
        return None
    from comfy.ldm.wan.vae2_2 import count_conv3d, patchify
    h, w = z.shape[-2:]
    vae.throw_exception_if_invalid()
    kind = mm.dtype_size(vae.vae_dtype)
    if fast_vae.of(vae):
        need = max(FAST * h * w * 2 + BEHIND[1] * H * W * 2, fast_vae.READ * 256 * H * W + BEHIND[0] * h * w * 2) + 1.5 * fast_vae.WEIGHTS
        try:
            with mm.cuda_device_context(vae.device):
                mm.free_memory(min(need, .8 * mm.get_total_memory(vae.device)), vae.device)
                if mm.get_free_memory(vae.device) >= .9 * need:
                    decoder, encoder, grow = fast_vae.Decoder(vae.first_stage_model, vae.device), fast_vae.Encoder(vae.first_stage_model, vae.device), _grower(clean, H, W, net)
                    out = []
                    for piece, after in _with_next(x.permute(0, 3, 1, 2) for x in decoder.stream(z)):
                        check()
                        out.append(encoder(grow(piece, after).permute(0, 2, 3, 1)))
                    return Wan22().process_in(torch.cat(out, 1)[None].cpu())[0]
        except mm.InterruptProcessingException:
            raise
        except Exception as e:
            if not isinstance(e, torch.cuda.OutOfMemoryError):
                fast_vae.failed(e)
        finally:
            decoder = encoder = grow = out = piece = after = None
            fast_vae.rest()
    need = max(WORK * h * w * kind + BEHIND[1] * H * W * kind, 3300 * 256 * H * W * kind + BEHIND[0] * h * w * kind)
    try:
        with mm.cuda_device_context(vae.device):
            mm.load_models_gpu([vae.patcher], memory_required=min(need, .8 * mm.get_total_memory(vae.device)), force_full_load=vae.disable_offload)
            if vae.patcher.get_free_memory(vae.device) < .9 * need:
                return None
            model, out = vae.first_stage_model, []
            known = [None] * count_conv3d(model.encoder)
            grow = _grower(clean, H, W, net)
            for piece, after in _with_next(vae.process_output(x[0].float()).transpose(0, 1) for x in stream(model, z.to(vae.device, vae.vae_dtype))):
                check()
                x = vae.process_input(grow(piece, after)).to(vae.vae_dtype).transpose(0, 1)[None]
                out.append(model.encoder(patchify(x, patch_size=model.patch_size), feat_cache=known, feat_idx=[0]))
            latent = model.conv1(torch.cat(out, 2)).chunk(2, dim=1)[0]
            return Wan22().process_in(latent.cpu().float())[0]
    except Exception as e:
        mm.raise_non_oom(e)
    piece = after = x = out = known = grow = None
    mm.soft_empty_cache()
    return None


def _in_ram(small, clean, H, W, device, check, net=None):
    """The decoded pictures [n, h, w, 3], enlarged: as many at once as the card has room for. If it is too full for the network even with one, the plain filter does it."""
    from comfy import model_management as mm
    big, most = torch.empty(len(small), H * 16, W * 16, 3), TOGETHER
    if net is not None:
        most = max(1, min(TOGETHER, int(.8 * mm.get_free_memory(device) / (ROOM * 256 * H * W))))
    for own, n in ((net, most), *(((net, 1),) if most > 1 else ()), (None, TOGETHER)) if net is not None else ((None, TOGETHER),):
        there = lambda at, n: small[at:at + n].to(device).float().permute(0, 3, 1, 2)
        try:
            grow = _grower(clean, H, W, own)
            for at in range(0, len(small), n):
                check()
                big[at:at + n] = grow(there(at, n), there(at + n, 1)[None] if at + n < len(small) else None).permute(0, 2, 3, 1).cpu()
            return big
        except Exception as e:
            mm.raise_non_oom(e)
            if own is None:
                raise
        grow = None                                                   # outside of `except`: the error held the tensors
        mm.soft_empty_cache()
        if n == 1:
            log.info("The card is too full for the network that enlarges the clip: the plain filter does it, as with upscaler at pixels.")


def by_vae(vae, device, check=lambda: None, load=lambda: None):
    """enlarge(clean [48, T, h, w], H, W) -> [48, T, H, W], both normalised: through the pictures. A network that does the same in the latents can take its place.
    load: gives a network that enlarges the pictures instead of the plain filter."""
    def enlarge(clean, H, W):
        net = load()
        done = _on_card(vae, clean, H, W, check, net)
        if done is not None:
            return done
        small = _decode(vae, clean, check)
        big = _in_ram(small, clean, H, W, device, check, net)
        del small, net
        check()
        return _encode(vae, big)
    return enlarge


def by_latents(device):
    """The same without the pictures, for a change between two small sizes: so early, nearly all of the clip is still noise."""
    def enlarge(clean, H, W):
        x = F.interpolate(clean.to(device).float().transpose(0, 1), scale_factor=factor(clean, H, W), mode="bicubic")[..., :H, :W].transpose(0, 1)
        return x if x.shape[-2] == H else torch.cat([x, x[..., -1:, :].expand(-1, -1, H - x.shape[-2], -1)], -2)
    return enlarge


def shrink(vae, latent, h, w, still=False, check=lambda: None):
    """A given clip, or one given latent frame of it, at the small size. still: a frame that is not the first; it stands for four pictures at the end of a still video."""
    with torch.inference_mode():
        out = _shrink(vae, latent, h, w, still, check)
    return out.detach().to("cpu", torch.float32, copy=True)


def _shrink(vae, latent, h, w, still, check):
    pictures = _decode(vae, latent.expand(-1, 3, -1, -1) if still else latent, check)
    pictures = pictures[-1:] if still else pictures
    high = min(h * 16, round(pictures.shape[1] * w / latent.shape[-1]))                    # the same factor both ways; what is missing at the bottom repeats the last row
    out = []
    for some in pictures.split(TOGETHER):
        x = F.interpolate(some.float().permute(0, 3, 1, 2), size=(high, w * 16), mode="bicubic", antialias=True).clamp(0, 1)
        out.append(F.pad(x, (0, 0, 0, h * 16 - high), mode="replicate").permute(0, 2, 3, 1))
    out = torch.cat(out)
    return _encode(vae, out.expand(9, -1, -1, -1) if still else out)[:, -1:] if still else _encode(vae, out)


def leave_card(vae):
    """The VAE's memory on the card for the model again."""
    from comfy import model_management as mm
    try:
        mm.unload_model_and_clones(vae.patcher)
    except (AttributeError, TypeError):                              # another ComfyUI
        mm.unload_all_models()
    mm.soft_empty_cache()


def card_gb(vae, T, small, large):
    """GB of the card that the change of size takes if nothing has to be cut into tiles. small, large: rows and columns of the latents."""
    try:
        need = max(vae.memory_used_decode((1, 48, T, *small), vae.vae_dtype), vae.memory_used_encode((1, 3, 4 * T - 3, *(16 * n for n in large)), vae.vae_dtype))
        return (need + vae.patcher.model_size()) / 1e9 + 1
    except Exception:                                                # another kind of VAE: then the model makes room
        return float("inf")


# ---- the plan of a clip

def _slower(clip, choice):
    """Whether full attention is faster than Mamad-Attn at this size on this card."""
    from .sparse import _card, slower_below
    return clip.V < slower_below(choice, _card())


class Small:
    """The small part of one run. steps: how many steps, or passes when another sampler leads. levels: noise levels of the video in all steps, at the small size. width, height: of the small steps.
    states: what each clip starts from, [(video, sound)]. noise: the video noise of each clip at its own size. frames: the given latent frames at the small size.
    finish(clean, which): the enlarged clean video of a clip. gb: room on the card for that. rest(): gives the card back. seconds: how long the change took.
    into: (width, height) of the size that comes next, if that is a small one too. before: the Small in front of this one, whose steps count from the start of the clip too."""
    before, new = None, None                                         # new: cells that begin from pure noise, see steps.sample()

    def __init__(self, choice, k, n, width, height, levels, device, T, check=lambda: None, into=None):
        self.steps, self.count, self.width, self.height, self.levels = k, n, *size_for(width, height, choice.scale), levels
        w, h = into or (width, height)
        self.full, self.grid, self.seconds, self.stayed, self.network = (h // 16, w // 16), (T, self.height // 16, self.width // 16), 0., None, choice.network
        self.whole, self.states, self.noise, self.frames, self.device = width, None, None, {}, device
        own, for_pictures, layers = choice.enlarge or (by_latents(device) if into else None), False, False
        if choice.network and not choice.enlarge:
            from .upscale import by_layers, by_network, by_pictures, has_layers, look, scales
            name, ratio, wrong = os.path.basename(choice.network), self.full[1] / self.grid[2], None
            try:
                kind = look(choice.network)[0]                                                 # a wrong file is found before the first step
            except ValueError as e:
                kind, wrong = None, f". {str(e).removeprefix('upscaler: ')}"
            if kind == "twice" and ratio != 2:
                wrong = f", which only doubles the size, and here it grows {ratio:.3g} times. It needs a step to exactly twice the size, for example scale 0.5 with one Small Steps."
            elif kind == "between" and not has_layers(choice.vae):
                wrong = ", which works with layers of the Wan 2.2 VAE. Connect wan2.2_vae.safetensors from ComfyUI's own Load VAE to use it."
            if wrong:
                self.network, kind = _spare(choice)                                            # another one that stays in the latents
                choice = replace(choice, network=self.network)
                changed(f"Small steps: {os.path.basename(self.network) if self.network else 'a plain filter' if own else 'pixels'} instead of {name}{wrong}")
            for_pictures, layers = kind == "pictures", kind == "between"
            if layers and (known := scales(choice.network)) and not any(a - .015 <= 1 / ratio <= b + .015 for a, b in known):         # sizes are multiples of 16, so a scale is never exact
                text = [f"{a:g}" if a == b else f"{a:g} to {b:g}" for a, b in known]
                note(f"Small steps: {os.path.basename(choice.network)} was trained for scale {' and '.join(text)}, and here it is {1 / ratio:.2g}. {'' if into else 'pixels is more exact there.'}".rstrip())
        if choice.network and not choice.enlarge:
            own = own if for_pictures else by_layers(choice.network, choice.vae, device, check) if layers else by_network(choice.network, device, check)
        self.enlarge = own or (by_pictures(choice.network, choice.vae, device, check) if for_pictures else by_vae(choice.vae, device, check))
        self.detail, self.crisp = 0., None
        if choice.detail and not layers:                                                       # v1 alone, or no network of ours
            note(f"Small steps: detail {choice.detail:g} changes nothing here. It works with v2, v3 and v4 of our upscaler.")
        elif choice.detail and not choice.crisp:
            changed(f"Small steps: detail 0 instead of {choice.detail:g}, because {CRISP} is missing. Press Download in 'MAGI-2 Home Small Steps'.")
        elif choice.detail:
            from .upscale import by_network
            self.detail, self.crisp = choice.detail, by_network(choice.crisp, device, check)
        self.way = "in the latents" if own else "through the pictures"
        self.way += f", {os.path.basename(choice.network)}" if choice.network and not choice.enlarge and (for_pictures or own) and not (for_pictures and own) else ""
        self.way += f", detail {self.detail:g}" if self.detail else ""
        self.light = choice.light
        self.way += f", light {self.light:g}" if self.light else ""
        self.gb = 4. if layers else 2. if own else card_gb(choice.vae, T, self.grid[1:], self.full)
        self.rest = lambda: None if own and not layers or choice.vae is None else leave_card(choice.vae)

    def chain(self):
        """All small sizes of the clip, the first one first."""
        return [*(self.before.chain() if self.before else ()), self]

    def still(self):
        """Given frames, a first picture or the clip before, keep their own light. So `light` does nothing beside them, at no size, and nothing jumps where they meet."""
        for one in self.chain():
            one.way, one.light = one.way.removesuffix(f", light {one.light:g}"), 0.

    def finish(self, clean):
        """The clean idea [48, T, h, w] -> the same at the clip's own size, an ordinary tensor."""
        began = time.perf_counter()
        with torch.inference_mode():
            out = self.enlarge(clean, *self.full)
            if self.detail:                                                                     # one network after the other: no more memory than for one
                out = out + self.detail * (self.crisp(clean, *self.full).to(out) - out) if self.detail < 1 else self.crisp(clean, *self.full)
            if self.light:
                out = lit(out, clean, self.full[1] / self.grid[2], self.light)
        log.info("Enlarged in %.1f s: %s", time.perf_counter() - began, self.way)
        if out.shape[-3:] != (self.grid[0], *self.full):
            raise RuntimeError(f"The enlarged clip has the shape {tuple(out.shape)}, not {(48, self.grid[0], *self.full)}.")
        return out.detach().to("cpu", torch.float32, copy=True)

    def begin(self, clean, sound, level, which):
        """What the clip goes on from at its own size: (video, sound)."""
        clean, noise = self.finish(clean).to(self.device), self.noise[which].to(self.device)
        return (1 - level) * clean + level * noise, sound

    def dress(self, clip, tiny, choice, levels, give, *more):
        """The attention that the user chose, for all sizes of a clip. first_step and last_step count through the whole clip. tiny: the clip at its small sizes, the first one first. levels: of the video at its own size."""
        tiny, chain = tiny if isinstance(tiny, list) else [tiny], self.chain()
        for one, smaller in zip([*tiny[1:], clip], tiny):
            one.small = smaller
        if choice is None or choice.method == "full":
            return clip
        from .layout import first_step
        kinds = lambda levels: len({round(float(v), 6) for v in levels})                  # a step is a noise level, however often the sampler runs the model there
        n = kinds(levels[:-1])
        lora = getattr(choice, "lora", None)
        first, last = choice.first or first_step(choice.method, n, bool(lora), getattr(choice, "short", 0)), min(choice.last, n)
        k = 0
        for one, s in zip(tiny, chain):
            at, k = k, kinds(levels[:s.steps])
            if first > last or first > k or last <= at:                                     # none of it is at this size
                continue
            if not choice.first and choice.method == "mamad" and _slower(one, choice):
                one.attention_note = f"Attention: full in the small steps, because it is faster than Mamad-Attn at {s.width} x {s.height}."
                continue
            give(one, choice if last <= k and first > at else replace(choice, first=max(first, at + 1), last=min(last, k)), s.levels, *more)
            if getattr(one, "sparse", None):
                one.sparse.shift *= s.width / s.whole
        if first > last or first > k:                                                      # all of it is in the large steps, or nowhere
            return give(clip, choice, levels, *more)
        return give(clip, replace(choice, first=k + 1, last=last), levels, *more) if last > k else clip


def choose(choices, video, noise, sigmas):
    """Checks what the nodes ask for against the clip -> [(Choice, number of steps from the start of the clip)], the smallest size first. choices: of one or several nodes. video: shape [clips, 48, T, h, w].
    noise: its noise. sigmas: noise levels."""
    choices = sorted((c for c in choices or () if c.steps > 0), key=lambda c: c.steps)
    if not choices:
        return []
    n, h, w, found = len(sigmas) - 1, video[-2] * 16, video[-1] * 16, []
    if n < 2:
        changed("Small steps: none, because this sampler makes only one step, and the last one always has the full size.")
        return []
    if float(sigmas[0]) < .9999 and not bool(noise.any()):
        changed("Small steps: none. latent_image already holds noise, and that cannot be made smaller. Set small_steps in front of the first sampler.")
        return []
    for c in choices:
        size, k = size_for(w, h, c.scale), min(c.steps, n - 1)
        if size == (w, h):
            changed(f"Small steps: {'none' if len(choices) == 1 else f'not at scale {c.scale:g}'}. {c.scale:g} times {w} x {h} is the same size after rounding to 16.")
            continue
        if k < c.steps:
            changed(f"Small steps: {k} instead of {c.steps}, because this sampler makes {n} steps, and the last one always has the full size.")
        if found and (k == found[-1][1] or size[0] < found[-1][2][0]):
            why = f"both end at step {k}" if k == found[-1][1] else "a clip can only become larger"
            changed(f"Small steps: the node with small_steps {c.steps} and scale {c.scale:g} is left out beside the one with {found[-1][0].steps} and {found[-1][0].scale:g}: {why}.")
            continue
        if found and size == found[-1][2]:                                                  # one longer part
            found.pop()
        found.append((c, k, size))
    if found:
        spans = [f"{a + 1}{f' to {k}' if k > a + 1 else ''} at {size[0]} x {size[1]}" for a, (_, k, size) in zip([0] + [k for _, k, _ in found], found)]
        note(f"Small steps: {', '.join(spans)}, the others at {w} x {h}.")
    return [(c, k) for c, k, _ in found]


def say_untested(what):
    if what:
        not_tested(f"Small steps are not tested yet with {' and '.join(what) if len(what) < 3 else ', '.join(what[:-1]) + ' and ' + what[-1]}.")


def for_clips(choices, noise, clean, levels, sounds, frames, shifts, device, check=lambda: None, new=None):
    """The Small of clips that our own loop makes, with the smaller ones before it, or None. noise: [clips, 48, T, H, W]. clean: the given clips, normalised, only needed below noise level 1.
    None: the noise is what they start from. levels: of video and sound in all steps. sounds: what each clip's sound starts from. frames: {number: given latent frame [48, 1, H, W]}. shifts: of video and sound.
    new: [T, H, W] cells that begin from pure noise beside a given clip."""
    found, small, (H, W) = choose(choices, noise.shape, noise, levels[0]), None, noise.shape[-2:]
    sizes = [size_for(W * 16, H * 16, choice.scale) for choice, _ in found]
    for i, (choice, k) in enumerate(found):
        into = sizes[i + 1] if i + 1 < len(sizes) else None
        one = Small(choice, k, len(levels[0]) - 1, W * 16, H * 16, small_levels(levels[0], sizes[i][0] / (W * 16), *shifts), device, noise.shape[2], check, into)
        one.before, small = small, one
        _, h, w = one.grid
        start = one.levels[0]
        one.noise = [part_noise(x.float().to(device), *one.full).cpu() if into else x.float() for x in noise]
        one.frames = {i: shrink(choice.vae, x, h, w, i > 0, check) for i, x in frames.items()}
        if not one.before:                                                                  # the clip starts here
            one.states = []
            if new is not None:
                one.new = F.interpolate(new[:, None].float(), size=(h, w), mode="area")[:, 0] > .5
            for b, x in enumerate(noise):
                x = part_noise(x.float().to(device), h, w).cpu()
                begun = x if start == 1 or clean is None else start * x + (1 - start) * shrink(choice.vae, clean[b], h, w, False, check)
                one.states.append((begun if new is None else torch.where(one.new, x, begun), sounds[b]))
        if choice.vae is not None and (frames or start != 1 and clean is not None):
            leave_card(choice.vae)
    if small and frames:
        small.still()
    return small


def sizes_of(clip):
    """A clip at all its sizes that are still to come, the first one first."""
    out = [clip]
    while getattr(out[0], "small", None):
        out.insert(0, out[0].small)
    return out
