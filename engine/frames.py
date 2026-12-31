"""Decoding with ComfyUI's Wan 2.2 VAE on any card. The decoder works through the clip one latent frame after the other and remembers what it needs of the past, so
finished frames can leave the card at once: a long clip needs no more card memory than a short one, and the result is bit for bit that of VAE Decode.
Where the card is too small for the whole picture, it is decoded in tiles that overlap. That differs a little from the whole picture."""
import contextlib
import gc
import logging
import os

import torch

log = logging.getLogger("MAGI-2 Home")
OVERLAP, LEAST = 8, 16                                    # latent pixels, 16 of the picture each: what two tiles share, and the smallest tile
WORK = 8000 * 256                                         # bytes per latent pixel and byte of a number, as in comfy/sd.py
FAST = 4500 * 256                                         # the same with fast_vae.py


class DecodeError(RuntimeError):
    pass


def spans(size, parts):
    """[(from, to)]: so many equal pieces of `size`, which overlap."""
    if parts == 1:
        return [(0, size)]
    long = -(-(size + (parts - 1) * OVERLAP) // parts)
    return [(a, a + long) for a in (round(i * (size - long) / (parts - 1)) for i in range(parts))]


def layouts(h, w):
    """Ways to cut a picture into tiles, (rows, columns), from the whole picture to the smallest tiles. The longer side is cut first."""
    way = [(1, 1)]
    while True:
        rows, columns = way[-1]
        a, b = (spans(n, k)[0][1] for n, k in ((h, rows), (w, columns)))
        if max(a, b) <= LEAST:
            return way
        way.append((rows, columns + 1) if b >= a else (rows + 1, columns))


def area(h, w, layout):
    return spans(h, layout[0])[0][1] * spans(w, layout[1])[0][1]


_tile = []


@contextlib.contextmanager
def tile_size(pixels):
    """What a node asks for: the most pixels of a tile's side. 0: as large as the card allows."""
    _tile.append(pixels)
    try:
        yield
    finally:
        _tile.pop()


def at_most(way, h, w, pixels):
    """The first of these layouts whose tiles have at most so many pixels on each side, or the last one. 0: the first."""
    return next((i for i, layout in enumerate(way) if not pixels or max(spans(h, layout[0])[0][1], spans(w, layout[1])[0][1]) * 16 <= pixels), len(way) - 1)


def ramp(all_, i, scale):
    """Weights of tile i along one side. They fall towards its inner edges, and where tiles overlap, they add up to 1."""
    size = all_[-1][1] * scale
    x = torch.arange(size) + .5
    tents = [torch.minimum(x - a * scale if a else torch.full_like(x, 1e6), b * scale - x if b * scale < size else torch.full_like(x, 1e6)).clamp(0, OVERLAP * scale) for a, b in all_]
    a, b = all_[i]
    return (tents[i] / sum(tents))[a * scale:b * scale]


def stream(model, z):
    """What model.decode(z) gives, one latent frame after the other: [1, 3, 1 or 4, H, W]."""
    from comfy.ldm.wan.vae2_2 import count_conv3d, unpatchify
    known, x = [None] * count_conv3d(model.decoder), model.conv2(z)
    for i in range(z.shape[2]):
        yield unpatchify(model.decoder(x[:, :, i:i + 1], feat_cache=known, feat_idx=[0], **({"first_chunk": True} if i == 0 else {})), patch_size=model.patch_size)


def fits_here(vae, z):
    """Whether this is ComfyUI's own Wan 2.2 VAE as we know it. Any other keeps its own way."""
    try:
        import inspect
        from comfy.ldm.wan.vae2_2 import Decoder3d, WanVAE, count_conv3d, unpatchify  # noqa: stream() needs them, and an older ComfyUI may not have them
        if "first_chunk" not in inspect.signature(Decoder3d.forward).parameters:
            return False
        return type(vae.first_stage_model) is WanVAE and vae.first_stage_model.patch_size == 2 and z.ndim == 5 and len(z) == 1 and not any(getattr(vae, "seamless_tiling", ()))
    except (ImportError, AttributeError):
        return False


def _free_ram():
    from .settings import free_ram_gb
    try:
        return free_ram_gb() * 1e9
    except Exception:
        return float("inf")


@torch.inference_mode()
def decode(vae, z, check=lambda: None, progress=lambda done, total: None, say=log.info):
    """latent [1, 48, T, h, w] -> (pictures [frames, H, W, 3] from 0 to 1, what was done, or None if it was the usual way)."""
    from comfy import model_management as mm
    from . import fast_vae, give_back
    if not fits_here(vae, z):
        images = vae.decode(z)
        return images.reshape(-1, *images.shape[-3:]), None
    vae.throw_exception_if_invalid()
    t, h, w = z.shape[2:]
    shape, dtype, notes = (4 * t - 3, h * 16, w * 16, 3), vae.vae_output_dtype(), []
    size = lambda dtype: shape[0] * shape[1] * shape[2] * 3 * torch.empty(0, dtype=dtype).element_size()
    half = lambda: notes.append(f"frames kept with 16 bits per colour, {size(torch.float16) / 1e9:.1f} instead of {size(torch.float32) / 1e9:.1f} GB of RAM") or torch.float16
    if dtype == torch.float32 and size(dtype) > .8 * _free_ram():
        dtype = half()
    way, fast = layouts(h, w), fast_vae.of(vae)
    asked = at_most(way, h, w, _tile[-1] if _tile else 0)
    needs = lambda layout: (FAST if fast else WORK) * area(h, w, layout) * mm.dtype_size(vae.vae_dtype)
    room = lambda: _room(vae, needs(way[0]), fast)
    with mm.cuda_device_context(vae.device), fast_vae.used():
        free = room()
        at = next((i for i, layout in enumerate(way) if i >= asked and .8 * needs(layout) <= free), len(way) - 1)       # .8: the estimate is a high one. If it is too low, the next one follows
        try:
            out = torch.empty(shape, dtype=dtype)
        except (RuntimeError, MemoryError):                       # Windows refuses at once
            if dtype != torch.float32:
                raise
            out = torch.empty(shape, dtype=half())
        while True:
            try:
                _tiles(vae, z, out, way[at], check, progress, fast)
                break
            except Exception as e:
                broken = fast and not isinstance(e, (torch.cuda.OutOfMemoryError, mm.InterruptProcessingException))
                if broken:
                    fast_vae.failed(e)
                else:
                    mm.raise_non_oom(e)
                again = not broken and give_back.let_go(vae.device)       # what the last clip left on the card goes before the picture is cut into pieces
                if at + 1 == len(way) and not broken and not again:
                    raise DecodeError("The card has too little free memory even for decoding in the smallest pieces. Close other programs that use the card and press Run again: the clip itself is still there, "
                                      "only the decoding is repeated.") from None
            gc.collect()                                          # outside of `except`: the error held the tensors
            mm.soft_empty_cache()
            if again:
                continue
            if broken:
                fast = False
                free = room()
                at = next((i for i, layout in enumerate(way) if i >= asked and .8 * needs(layout) <= free), len(way) - 1)
                continue
            at = next((i for i in range(at + 1, len(way)) if area(h, w, way[i]) <= .75 * area(h, w, way[at])), len(way) - 1)
            say(f"The card is too full for this decoding: again in {way[at][0] * way[at][1]} pieces")
    if way[at] != (1, 1):
        notes.insert(0, f"decoded in {way[at][0] * way[at][1]} overlapping pieces, " + ("as tile_size says" if at == asked else "because the card is too small for the whole picture"))
    return out, "; ".join(notes)


@torch.inference_mode()
def pieces(vae, z, deep=False, first=0, last=None, check=lambda: None, progress=lambda done, total: None):
    """The frames first to last of decode(vae, z), one latent frame after the other as they leave the card: numpy [frames, H, W, 3] with 8 or 16 bits per colour.
    Only for the whole picture at once. If the card is too small for that, or anything else goes wrong: film.Again, and decode() finds a way."""
    from comfy import model_management as mm
    from . import fast_vae, film
    last, fast, at = 4 * z.shape[2] - 3 if last is None else last, fast_vae.of(vae), 0
    need = (FAST if fast else WORK) * z.shape[3] * z.shape[4] * mm.dtype_size(vae.vae_dtype)
    source = frames = None
    try:
        with mm.cuda_device_context(vae.device), fast_vae.used():
            vae.throw_exception_if_invalid()
            if .8 * need > _room(vae, need, fast):
                raise film.Again("the card is too small for the whole picture")
            if fast:
                source = fast_vae.Decoder(vae.first_stage_model, vae.device).stream(z)
            else:
                source = (vae.process_output(x[0].permute(1, 2, 3, 0).to(torch.float32, copy=True)) for x in stream(vae.first_stage_model, z.to(vae.device, vae.vae_dtype)))
            for n, frames in enumerate(source):
                check()
                some = frames[max(first - at, 0):max(last - at, 0)]
                at += len(frames)
                if len(some):
                    some = film.numbers(some, deep)
                    frames = None                                  # not on the card while the encoder takes them
                    yield some
                progress(n + 1, z.shape[2])
                if at >= last:                                     # what comes later changes nothing before it
                    break
    except (mm.InterruptProcessingException, film.Again, GeneratorExit):
        raise
    except Exception as e:
        full = isinstance(e, torch.cuda.OutOfMemoryError)
        if fast and not full:
            fast_vae.failed(e)
        elif not full:
            log.warning("The clip could not be saved while it was decoded: %s: %s", type(e).__name__, e)
        raise film.Again("the card is too full for the whole picture" if full else f"{type(e).__name__}: {e}") from None
    finally:
        if source is not None:
            source.close()
        source = frames = None


def _room(vae, need, fast):
    """Makes room on the card and says how much there is."""
    from comfy import model_management as mm
    from . import fast_vae
    most = min(need, .8 * mm.get_total_memory(vae.device))
    if fast:                                                      # it brings its own weights
        mm.free_memory(most + fast_vae.WEIGHTS, vae.device)
        return mm.get_free_memory(vae.device) - fast_vae.WEIGHTS
    mm.load_models_gpu([vae.patcher], memory_required=most, force_full_load=vae.disable_offload)
    return vae.patcher.get_free_memory(vae.device)


def _tiles(vae, z, out, layout, check, progress, fast=False):
    model, (h, w) = vae.first_stage_model, z.shape[3:]
    rows, columns = spans(h, layout[0]), spans(w, layout[1])
    tiles, one = [(i, j) for i in range(len(rows)) for j in range(len(columns))], layout == (1, 1)
    finish = (lambda x: x) if fast else lambda x: vae.process_output(x)                      # from -1 .. 1 to 0 .. 1, in place
    if fast:
        from .fast_vae import Decoder
        whole = Decoder(model, vae.device)
        pieces = lambda z: whole.stream(z, torch.float32 if out.dtype == torch.float32 else torch.float16)
    else:
        pieces = lambda z: (x[0].permute(1, 2, 3, 0) for x in stream(model, z.to(vae.device, vae.vae_dtype)))
    if not one:
        out.zero_()
    for k, (i, j) in enumerate(tiles):
        (a, b), (c, d), at = rows[i], columns[j], 0
        weight = None if one else (ramp(rows, i, 16)[:, None] * ramp(columns, j, 16))[None, :, :, None]
        for n, piece in enumerate(pieces(z[:, :, :, a:b, c:d])):
            check()
            piece = piece.to(out.device, out.dtype, copy=True)
            here = out[at:at + len(piece), a * 16:b * 16, c * 16:d * 16]
            here.copy_(finish(piece)) if one else here.add_(piece * weight.to(out.dtype))
            at += len(piece)
            progress(k * z.shape[2] + n + 1, len(tiles) * z.shape[2])
        del piece, here
    if not one:
        for part in out.split(16):
            finish(part)


def steps_in(vae, pictures, check):
    """What vae.encode(pictures) gives, bit for bit, with four pictures at a time on the card and in 16 bits: ComfyUI turns all of them into other numbers first and puts them on the card at once. None if this isn't its own Wan 2.2 VAE as we know it."""
    try:
        import comfy.sd
        from comfy import model_management as mm
        from comfy.ldm.wan.vae2_2 import WanVAE, count_conv3d, patchify
        model = vae.first_stage_model
        t, h, w, c = pictures.shape
        if type(vae) is not comfy.sd.VAE or type(model) is not WanVAE or model.patch_size != 2 or "encode" in vars(vae) or "encode" in vars(model) or c != 3 or t < 5 or t % 4 != 1 or h % 16 or w % 16 or any(vae.seamless_tiling) or vae.format_encoded is not None:
            return None
        need = vae.memory_used_encode((1, 3, t, h, w), vae.vae_dtype)
    except (ImportError, AttributeError):                            # another ComfyUI
        return None
    vae.throw_exception_if_invalid()
    with mm.cuda_device_context(vae.device):
        mm.load_models_gpu([vae.patcher], memory_required=need, force_full_load=vae.disable_offload)
        known, out = [None] * count_conv3d(model.encoder), []
        for some in (pictures[:1], *pictures[1:].split(4)):
            check()
            x = vae.process_input(some.movedim(-1, 0)[None]).to(vae.vae_dtype).to(vae.device)
            out.append(model.encoder(patchify(x, patch_size=model.patch_size), feat_cache=known, feat_idx=[0]))
        del known, x
        return model.conv1(torch.cat(out, 2)).chunk(2, dim=1)[0].to(vae.output_device).to(dtype=vae.vae_output_dtype())


def _usual(vae, pictures, whole, check):
    """ComfyUI's own way. With too little memory it works in tiles, which differs a little: then nothing is added to `whole`."""
    from comfy import model_management as mm
    failed = False
    try:
        out = steps_in(vae, pictures, check) if os.environ.get("MAGI2_ENCODE_STEPS") == "1" else None          # off until it has run on a card
        if out is not None:
            whole.append(1)
            return out
    except mm.InterruptProcessingException:
        raise
    except Exception as e:                                           # also a full card
        log.info("The pictures are encoded in ComfyUI's own way (%s: %s)", type(e).__name__, e)
        failed = True
    if failed:                                                       # outside of `except`: the error held the tensors
        mm.soft_empty_cache()
    if "encode_tiled_3d" in vars(vae) or not hasattr(vae, "encode_tiled_3d"):
        return vae.encode(pictures)
    tiles, usual = [], vae.encode_tiled_3d

    def tiled(*args, **more):
        tiles.append(1)
        return usual(*args, **more)
    vae.encode_tiled_3d = tiled
    try:
        out = vae.encode(pictures)
    finally:
        del vae.encode_tiled_3d
    if not tiles:
        whole.append(1)
    return out


def encode(vae, pictures, check=lambda: None, whole=None):
    """What vae.encode(pictures) gives, [1, 48, t, h, w], for pictures [frames, H, W, 3] from 0 to 1. whole: a list that gets an entry if it was made in one piece."""
    whole = [] if whole is None else whole
    from comfy import model_management as mm
    from . import fast_vae
    t, h, w = pictures.shape[:3]
    if t < 5 or t % 4 != 1 or h % 16 or w % 16 or not fast_vae.of(vae):
        return _usual(vae, pictures, whole, check)
    try:
        with torch.inference_mode(), mm.cuda_device_context(vae.device):
            mm.free_memory(min(fast_vae.WEIGHTS + fast_vae.READ * h * w, .8 * mm.get_total_memory(vae.device)), vae.device)
            one = fast_vae.Encoder(vae.first_stage_model, vae.device)
            out = []
            for some in (pictures[:1], *pictures[1:].split(4)):
                check()
                out.append(one(some[..., :3]))
            out = torch.cat(out, 1)[None].cpu()
            whole.append(1)
            return out
    except mm.InterruptProcessingException:
        raise
    except torch.cuda.OutOfMemoryError:
        pass
    except Exception as e:
        fast_vae.failed(e)
    finally:
        one = out = some = None
        fast_vae.rest()
    return _usual(vae, pictures, whole, check)
