"""'Continue Clip' towards the front, where = before: the new seconds end in the clip's first pictures. Those are the last latent frames of what the model makes, as in 'Bridge'; what follows them
lies behind the clip on the same timeline, at a smaller size, picture and sound. Decode then puts the new part in front of the clip, which stays as it is."""
import logging
import math
from dataclasses import dataclass

import torch

from . import bridge as B, continued as C, cuts, references as R, seam
from .alisson import OWN, Own
from .inputs import FADE, NOTES, _resample, fitted, wan
from .report import Changed
from .settings import SetupError
from ..nodes import WRONG_VAE

log = logging.getLogger("MAGI-2 Home")
SEEN = 2                                                             # latent frames, at least: two or more in a row are a video, also for Small Steps
START = 5                                                            # frames that Decode takes away, at least: the model begins with a still picture, as with a last picture in 'Empty Latent'


@dataclass(frozen=True)
class Later(Own):
    """The clip that comes after the new part, for Decode."""
    clip: object = None                                              # B.Clip. Its video is read again for Decode
    new: int = 0                                                     # new frames
    model_fps: float = 0.
    fit: str = "crop"
    match: bool = True
    detail: float = 0.

    def finish(self, images, audio, fps):
        """images, audio: the new part, then the clip's first pictures as the model saw them."""
        clip, (H, W) = self.clip, images.shape[1:3]
        k = max(1, round(fps / self.model_fps))                      # the Refiner of MAGI-2-ComfyUI puts a frame between every two
        new = turned(images[:k * self.new])                          # from here on backwards: its first frame lies beside the clip, as in C.join
        at = C.at_rate(len(new), fps, clip.fps)
        n = len(at)
        out = torch.empty((n + clip.count, H, W, 3), dtype=images.dtype)
        B.put(out[n:], clip, range(clip.count), W, H, self.fit)
        same = new[:cuts.same_shot(out[n:n + 2].flip(0), new)]       # beyond a cut there is another shot, with its own tones and detail
        if self.match and len(same):
            curve = C.match(out[n], same[0])
            C.bent(same, curve)
            log.info("Decode: the new part gets the tones of the clip. Black, grey and white change by %s of 255.", ", ".join(f"{255 * (curve[i].mean().item() - i / (C.LEVELS - 1)):+.0f}" for i in (0, C.LEVELS // 2, C.LEVELS - 1)))
        if self.detail and len(same):
            old = out[n:n + C.GROUP * k].flip(0)
            seam.blend(old[-2:], same, fps, strength=self.detail)
            seam.even(old, same, fps, C.GROUP * k, strength=self.detail, device=seam.place(H, W, C.GROUP * k))
        for i, j in enumerate(at):
            out[n - 1 - i] = new[j]
        rate, seconds = audio["sample_rate"], n / clip.fps
        start, sound = round(seconds * rate), torch.zeros(2, round(len(out) / clip.fps * rate))
        end = round(self.new / self.model_fps * rate)                # of the new part in what the model made. Both end at the same moment
        made = audio["waveform"][0][:, max(0, end - start):end].expand(2, -1).clone()
        old = _resample(clip.sound.waveform, clip.sound.sample_rate, rate)[:, :sound.shape[1] - start].expand(2, -1) if clip.sound else torch.zeros(2, 1)
        soft = min(round(FADE * rate), made.shape[1], old.shape[1] if clip.sound else made.shape[1])
        if soft:                                                     # the model's sound goes out while the clip's first moment, mirrored, comes in: the clip's own sound stays as it is, and nothing jumps
            t = (torch.arange(soft) + 1) / soft * math.pi / 2
            made[:, -soft:] = made[:, -soft:] * t.cos() + (old[:, :soft].flip(-1) * t.sin() if clip.sound else 0)
        sound[:, start - made.shape[1]:start] = made
        if clip.sound:
            sound[:, start:start + old.shape[1]] = old
        log.info("Decode: %.2f s new, then %.2f s of the clip.", seconds, clip.seconds)
        return out, {"waveform": sound[None], "sample_rate": rate}, clip.fps


def turned(frames):
    """The frames backwards, in place: a copy would need as much RAM again."""
    for i in range(len(frames) // 2):
        one = frames[i].clone()
        frames[i] = frames[-1 - i]
        frames[-1 - i] = one
    return frames


def numbers(count, fps, wanted, n):
    """B.first(), but it ends where the clip does."""
    at = B.first(count + 1, fps, wanted, n)
    return at[:next((i for i, x in enumerate(at) if x >= count), n)]


def lengths(seconds, rate, seen_seconds, there):
    """(new frames, frames in front of them that Decode takes away, latent frames of the clip, latent frames in all). there: the clip's frames at the model's rate."""
    new = max(1, math.ceil(seconds * rate - 1e-6))
    seen = max(SEEN, min(round(seen_seconds * rate / 4), math.ceil(there / 4)))
    n = math.ceil((START + new - 1) / 4)
    return new, 1 + 4 * n - new, seen, 1 + n + seen


def make(video, vae, seconds, seen_seconds, width, height, model_fps, fit, batch, match_colors, memory_seconds, memory_scale, audio, fps, memory_noise, memory_until, match_detail, say):
    """The LATENT of 'Continue Clip' with where = before."""
    from comfy.latent_formats import Wan22
    from comfy.nested_tensor import NestedTensor
    from . import official
    notes, clip = [], B.look(video, audio, fps, (seen_seconds + memory_seconds) * C.NEAR + 2 + (16 / model_fps if model_fps else 0), 0, "The clip to continue")
    h, w = clip.head.shape[1:3]
    W, H, rate, *_ = C.shape(w, h, clip.count, clip.fps, seconds, 0., width, height, model_fps)
    new, lead, seen, T = lengths(seconds, rate, seen_seconds, clip.seconds * rate)
    begins = (lead + new) / rate                                     # the clip's first moment in what the model makes
    pick = fitted(clip.head[B.first(len(clip.head), clip.fps, rate, 4 * seen)], W, H, fit)
    given = wan(vae, torch.cat([pick[:1].expand(B.RUN_UP, -1, -1, -1), pick]))               # the first latent frame of any video is one picture, so a run-up comes before them
    if given.shape[1] != (B.RUN_UP - 1) // 4 + 1 + seen:
        raise SetupError(WRONG_VAE)

    film, voice = torch.zeros(1, 48, T, H // 16, W // 16), torch.zeros(1, 64, official._sound(T, rate))
    masks = [torch.ones_like(x[:, :1]) for x in (film, voice)]
    film[:] = Wan22().process_out(torch.cat([given[:, :1], given[:, -seen - 1:-seen].expand(-1, T - 1 - seen, -1, -1), given[:, -seen:]], 1)[None])
    masks[0][:, :, -seen:] = 0
    if clip.sound:
        if clip.sound.channels > 2:
            notes.append(R.mixed("The clip's sound", clip.sound.channels))
        token = math.ceil(begins * R.SOUND_HZ / 1024)
        heard = B.hear(clip.sound, token * 1024 / R.SOUND_HZ - begins, voice.shape[2] - token)
        voice[:, :, token:token + len(heard)], masks[1][:, :, token:token + len(heard)] = heard.T, 0
    past = memory(vae, clip, W, H, rate, 4 * seen, voice.shape[2] * 1024 / R.SOUND_HZ - begins, memory_seconds, memory_scale, fit)

    clip.head = clip.tail = None                                     # Decode reads the clip again
    own = Later(None, 0, 0., torch.zeros(0, 64), clip, new, rate, fit, match_colors, match_detail)
    many = lambda some: NestedTensor([x.repeat(batch, *[1] * (x.ndim - 1)) for x in some])
    change = "" if (W, H) == (w, h) else f" {w} x {h} -> {W} x {H}."
    more = "" if past is None else f", hears the {past.before:.2f} s after that" if past.keep else f" and the {past.before:.2f} s after that at {past.videos[0].shape[-1] * 16} x {past.videos[0].shape[-2] * 16}"
    line = f"Makes what happens before a clip of {clip.seconds:.2f} s: the model sees its first {4 * seen / rate:.2f} s{more}{'' if clip.sound else ', without sound,'} and adds {new / rate:.2f} s in front, at {rate:g} frames per second.{change}"
    known = {C.AFTER: "before" + B.key(pick)}
    if past is not None:
        past.soft, past.until = memory_noise, memory_until
        known[C.PAST] = past
    C.remember(film, past, True)
    say(line)
    notes.append(("" if past is None else f"memory_seconds {memory_seconds:g}, memory_scale {memory_scale:g}, memory_noise {memory_noise:g}, memory_until {memory_until:g}, ") + f"match_colors {'on' if match_colors else 'off'}, match_detail {match_detail:g}")
    notes.append(Changed(line) if change and not width and not height else line)
    if rate not in (12.5, 25.):                                      # as 'Empty Latent' does it
        known[official.RATE] = rate
        official._made[T, voice.shape[2]] = rate
    return {**known, "samples": many([film, voice]), "noise_mask": many(masks), "magi2_still": 0, "magi2_lead": lead, OWN: own, NOTES: notes}


def memory(vae, clip, W, H, rate, given, start, seconds, scale, fit):
    """What comes after the given pictures, from the last of them on, as Latents with later. start: the second of the clip at which its sound goes on there."""
    there = numbers(clip.count, clip.fps, rate, given + math.ceil(seconds * rate) + 4)[given - 1:]
    k = min(round(seconds * rate / 4), (len(there) - 1) // 4)
    if k < 1:
        return None
    if scale <= C.UNSEEN:                                            # only their sound, as in C._past
        if not clip.sound:
            return None
        out = R.Latents(videos=[torch.zeros(48, k + 1, 1, 1)], video_fps=[rate], keep=[torch.zeros(0, dtype=torch.int64)])
    else:
        small = lambda x: max(16, round(x * scale / 16) * 16)
        pick = fitted(clip.head[there[:4 * k + 1]], W, H, fit)
        out = R.Latents(videos=[wan(vae, fitted(pick, small(W), small(H), "stretch")).cpu()], video_fps=[rate])
    out.before, out.later = 4 * k / rate, True
    if clip.sound:
        heard = B.hear(clip.sound, start, math.floor(out.before * R.SOUND_HZ / 1024))
        if len(heard):
            out["ref_audios"], out["audio_parents"] = [heard.cpu()], [0]
    return out
