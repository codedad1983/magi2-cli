"""'MAGI-2 Home Change Seconds': a part of a finished clip is made again, with other words. The model sees the clip before and after it, picture and sound, and makes what lies between.
Decode puts only the new part into the clip. Everything outside it stays as it was."""
import hashlib
import logging
import math
from dataclasses import dataclass

import torch

from . import ear_vae, references as R
from .alisson import OWN, Own
from .continued import AFTER, HALO, bent, match, pieces, size_for, whole
from .inputs import FADE, NOTES, RATES, STATS, _resample, scaled, wan
from .report import Changed
from .settings import SetupError
from ..nodes import STILL, _empty_card, _part

log = logging.getLogger("MAGI-2 Home")
BOTH, PICTURE, SOUND = WHAT = "picture and sound", "picture", "sound"
MOST = 32                                                            # frames per second that the model makes. A faster clip gets new pictures at half its rate, and so on
NONE = torch.zeros(0, 64)


@dataclass(frozen=True)
class Window:
    """What the model computes, counted in its own frames. Its frame m is frame m * step of the clip."""
    step: int
    fps: float                                                       # of the model
    start: int                                                       # the first frame it sees. Below 0: extra ones that Decode takes away
    a: int                                                           # the first new frame
    b: int                                                           # the first old one after the gap
    last: int                                                        # the last frame it sees. Behind the clip's end: its last picture again, or extra new ones
    T: int                                                           # latent frames
    lead: int = 0
    still: int = 0

    def given(self, i):
        """Whether latent frame i shows only old pictures."""
        first = self.start + max(0, 4 * i - 3)
        return self.a > 0 and first + (3 if i else 0) < self.a or not self.still and first >= self.b


def window(count, fps, start, end, seen=3., model_fps=0.):
    """The Window for the seconds from start to end of a clip with so many frames. The gap begins exactly where it was asked for; it ends at most three frames later, because the model makes frames in fours."""
    step = max(1, round(fps / model_fps) if model_fps else math.ceil(fps / MOST - 1e-6))
    rate = fps / step
    n = math.ceil(count / step)
    a = min(max(0, math.floor(start * rate + 1e-4)), n - 1)
    b = max(a + 1, math.ceil(end * rate - 1e-4)) if end > 0 else n
    side = max(0, round(seen * rate / 4))
    lead = 0
    if a:
        s = a - 1 - 4 * min(side, (a - 1) // 4)
    else:                                                            # as with a last picture and no first one: the model needs a run-up
        lead = 5 + -b % 4 if b < n else 0
        s = -lead
    b = s + 1 + 4 * math.ceil((b - s - 1) / 4)
    if b >= n:
        T = math.ceil((n + STILL - s - 1) / 4) + 1
        return Window(step, rate, s, a, n, s + 4 * (T - 1), T, lead, s + 4 * (T - 1) + 1 - n)
    T = (b - s - 1) // 4 + min(max(1, side), math.ceil((n - b) / 4)) + 1
    return Window(step, rate, s, a, b, s + 4 * (T - 1), T, lead, 0)


def read(video, audio, fps, start, end, seen, model_fps):
    """(the clip's frames that the model sees, the Window, number of frames, their rate, R.Sound or None). Goes through the clip once and keeps only what is needed."""
    whole_sound, some, at, last = [], {}, 0, None
    fps = float(fps if isinstance(video, torch.Tensor) else video.get_frame_rate() if hasattr(video, "get_frame_rate") else video.get_components().frame_rate)
    far = window(1 << 40, fps, start, end if end > 0 else start + 1, seen, model_fps)       # as if the clip had no end
    first, stop = max(0, far.start) * far.step, float("inf") if end <= 0 else (far.last + 1) * far.step
    for x in pieces(video, whole_sound if audio is None else None):
        for i in range(max(0, first - at), min(len(x), max(0, stop - at)) if stop < float("inf") else len(x)):
            if (at + i) % far.step == 0:
                some[(at + i) // far.step] = x[i].clone()
        at, last = at + len(x), x[-1].clone()
    if not at:
        raise SetupError("The clip has no pictures. Choose another file, or check what is connected to video.")
    if start >= at / fps:
        raise SetupError(f"The clip is {at / fps:.2f} s long, so nothing begins at {start:g} s. Set 'from' to an earlier moment.")
    if 0 < end <= start:
        raise SetupError(f"The part ends at {end:g} s, before it begins at {start:g} s. Set 'to' to a later moment, or to 0 for the clip's end.")
    w = window(at, fps, start, end, seen, model_fps)
    n = math.ceil(at / w.step)
    frames = torch.stack([some.get(min(max(m, 0), n - 1), last) for m in range(w.start, w.last + 1)])
    if audio is not None:
        whole_sound = [audio["waveform"], audio["sample_rate"]]
    wave = whole_sound[0] if whole_sound else None
    return frames, w, at, fps, R.sound({"waveform": wave, "sample_rate": whole_sound[1]}) if wave is not None and wave.numel() else None


def resized(frames, width, height):
    """Pictures [n, H, W, 3] at the size of the model. Up to 15 pixels too few are filled with the edge, so that nothing gets softer."""
    h, w = frames.shape[1:3]
    if 0 <= width - w < 16 and 0 <= height - h < 16:
        return torch.nn.functional.pad(frames.movedim(-1, 1), (0, width - w, 0, height - h), mode="replicate").movedim(1, -1) if (w, h) != (width, height) else frames
    return scaled(frames.movedim(-1, 1), width, height, "stretch").movedim(1, -1)


def back(frames, width, height, size):
    """The same the other way round. size: of the model."""
    if 0 <= size[0] - width < 16 and 0 <= size[1] - height < 16 and tuple(frames.shape[1:3]) == (size[1], size[0]):
        return frames[:, :height, :width]
    return scaled(frames.movedim(-1, 1), width, height, "stretch").movedim(1, -1).clamp(0, 1)


def hear(wave, first, tokens, before=True, after=True):
    """`tokens` sound tokens of a wave [2, samples] at 44.1 kHz from its sample `first` on, normalised [tokens, 64]. before, after: whether the encoder hears what lies beside them.
    Otherwise it hears the edge, mirrored: so it notices no cut, and no word of the old sound gets through."""
    if tokens <= 0:
        return NONE
    end, side, mm = first + tokens * 1024, HALO * 1024, _empty_card()
    own = wave[:, max(0, first):max(0, end)]
    own = torch.nn.functional.pad(own, (max(0, -first), end - max(0, first) - own.shape[1] if end > 0 else 0))
    left = (wave[:, first - min(HALO, first // 1024) * 1024:first] if first > 0 else own[:, :0]) if before else own.flip(-1)[:, -side:]
    right = wave[:, max(0, end):max(0, end) + side] if after else own[:, :0]
    right = torch.cat([right, torch.cat([own, right], -1).flip(-1)[:, :side - right.shape[1]]], -1)
    try:
        with torch.inference_mode():
            return ear_vae.encode(_part("ear_vae.pyt", "reads the sound"), STATS, torch.cat([left, own, right], -1), mm.get_torch_device(), interrupt=mm.throw_exception_if_processing_interrupted)[left.shape[1] // 1024:][:tokens].clone()
    finally:
        mm.soft_empty_cache()


@dataclass(frozen=True)
class Old(Own):
    """The clip that is changed, for Decode."""
    clip: object = None                                              # ComfyUI's VIDEO or its frames. A VIDEO is read again for Decode: until then its frames would fill the RAM
    count: int = 0
    fps: float = 0.
    at: Window = None
    sound: object = None                                             # R.Sound of the whole clip, or None
    gap: tuple = None                                                # seconds between which the sound is new, None: the old one stays
    pictures: bool = True                                            # whether the pictures are new
    size: tuple = None                                               # width and height at which the model works
    match: bool = True

    def finish(self, images, audio, fps):
        return finish(self, images, audio, fps)


def finish(own, images, audio, fps):
    """The old clip with the new part in it. images begin with frame max(0, start) of the model."""
    w, out, i = own.at, None, 0
    for x in pieces(own.clip):
        out = torch.empty((own.count, *x.shape[1:]), dtype=x.dtype) if out is None else out
        out[i:i + len(x)] = x
        i += len(x)
    H, W = out.shape[1:3]
    if own.pictures:
        times = max(1, round(fps / w.fps))                           # the Refiner of MAGI-2-ComfyUI puts a frame between every two
        a, b = w.a * w.step, min(own.count, w.b * w.step)
        at = [min(len(images) - 1, math.floor((f / w.step - max(0, w.start)) * times + 1e-6)) for f in range(a, b)]
        new = back(images[at].clone(), W, H, own.size).to(out.dtype)
        if own.match:
            curves = [match(out[a - 1], new[0]) if a else None, match(out[b], new[-1]) if b < own.count else None]
            known = [c for c in curves if c is not None]
            if known:
                left, right = known[0], known[-1]
                for n in range(len(new)):
                    bent(new[n:n + 1], left.lerp(right, (n + .5) / len(new)))
                log.info("Decode: the new part gets the tones of the clip around it. Grey changes by %s of 255.", " and ".join(f"{255 * (c[len(c) // 2].mean().item() - .5):+.0f}" for c in known))
        out[a:b] = new
    seconds = own.count / own.fps
    rate = own.sound.sample_rate if own.sound and own.sound.sample_rate in RATES and own.sound.sample_rate >= 44100 else 44100
    length = round(seconds * rate)
    sound = _resample(whole(own.sound, seconds), own.sound.sample_rate, rate)[:, :length].expand(2, -1).clone() if own.sound else torch.zeros(2, length)
    sound = torch.nn.functional.pad(sound, (0, length - sound.shape[-1]))
    if own.gap:
        model = _resample(audio["waveform"][0].float().cpu(), audio["sample_rate"], rate).expand(2, -1)
        a, b, zero = max(0, round(own.gap[0] * rate)), min(length, round(own.gap[1] * rate)), round(max(0, w.start) / w.fps * rate)
        new = model[:, max(0, a - zero):max(0, b - zero)]
        new = torch.nn.functional.pad(new, (0, b - a - new.shape[-1])).clone()
        n = min(round(FADE * rate), (b - a) // 2)
        t = (torch.arange(n) + .5) / n * math.pi / 2
        if a:                                                        # the old sound goes on for a moment while the new one comes in
            new[:, :n] = new[:, :n] * t.sin() + sound[:, a:a + n] * t.cos()
        if b < length:
            new[:, -n:] = new[:, -n:] * t.cos() + sound[:, b - n:b] * t.sin()
        sound[:, a:b] = new
    return out, {"waveform": sound[None], "sample_rate": rate}, own.fps


def make(video, vae, start, end, what=BOTH, seen=3., width=0, height=0, model_fps=0., batch=1, match_colors=True, audio=None, fps=12.5, say=lambda text: None):
    """The LATENT: the clip around the gap, and in the gap the old clip, which the noise covers. With a denoise below 1, the new part keeps something of it."""
    from comfy.latent_formats import Wan22
    from comfy.nested_tensor import NestedTensor
    from . import official
    notes = []
    frames, w, count, own_fps, sound = read(video, audio, fps, start, end, seen, model_fps)
    h0, w0 = frames.shape[1:3]
    if width or height or w0 * h0 > 1280 * 720:
        W, H = size_for(w0, h0, width, height)
    else:
        W, H = (max(16, math.ceil(x / 16) * 16) for x in (w0, h0))
    seconds, zero = count / own_fps, w.start / w.fps
    latent = wan(vae, resized(frames, W, H))
    if latent.shape[1] != w.T:
        from .. import nodes
        raise SetupError(nodes.WRONG_VAE)
    pictures, voice = what != SOUND, what != PICTURE
    video_latent, heard = Wan22().process_out(latent[None]), torch.zeros(1, 64, official._sound(w.T, w.fps))
    masks = [torch.zeros_like(x[:, :1]) for x in (video_latent, heard)]
    if pictures:
        for i in range(w.T):
            masks[0][:, :, i] = 0 if w.given(i) else 1
    second = R.SOUND_HZ / 1024                                       # sound tokens in a second
    tokens, there = heard.shape[2], min(heard.shape[2], math.floor((seconds - zero) * second + 1e-3))
    begin, stop = ((w.a / w.fps, min(seconds, w.b / w.fps)) if pictures else (start, min(end, seconds) if end > 0 else seconds))
    n1, n2 = max(0, math.floor((begin - zero) * second + 1e-3)), min(there, math.ceil((stop - zero) * second - 1e-3))
    if begin <= 0:
        n1 = 0
    gap = (max(0., n1 / second + zero), seconds if stop >= seconds else n2 / second + zero) if voice else None
    masks[1][:] = 1
    if sound is not None:
        if sound.channels > 2:
            notes.append(R.mixed("The clip's sound", sound.channels))
        wave = _resample(whole(sound, seconds), sound.sample_rate, R.SOUND_HZ).expand(2, -1)
        shift, lead = round(zero * R.SOUND_HZ), math.ceil(max(0., -zero) * second)      # before the clip there is no sound
        heard[0, :, :there] = hear(wave, shift, there).T
        keep = [(lead, n1, True, False), (n2, there, False, True)] if voice else [(lead, there, True, True)]
        for x, y, before, after in keep:
            if y > x:
                if voice:
                    heard[0, :, x:y] = hear(wave, shift + x * 1024, y - x, before, after).T
                masks[1][:, :, x:y] = 0
    old = Old(None, 0, 0., NONE, video, count, own_fps, w, sound, gap, pictures, (W, H), match_colors)

    many = lambda some: NestedTensor([x.repeat(batch, *[1] * (x.ndim - 1)) for x in some])
    a, b = (w.a / w.fps, min(seconds, w.b / w.fps)) if pictures else gap
    line = f"New {what} from {a:.2f} to {b:.2f} s of {seconds:.2f} s. The model sees the clip from {max(0., zero):.2f} to {min(seconds, (w.last + 1) / w.fps):.2f} s, at {W} x {H} and {w.fps:g} frames per second."
    if pictures and end > 0 and b - min(end, seconds) >= 1 / w.fps - 1e-6:
        line += f" It ends {b - end:.2f} s later than you asked, because the model makes four frames at a time."
    say(line)
    notes.append(line)
    if W * H < w0 * h0 and pictures and not width and not height:
        notes.append(Changed(f"The new part is made at {W} x {H} and enlarged to the clip's {w0} x {h0}. For more detail, type width and height."))
    known = {AFTER: hashlib.sha256(f"{a} {b}".encode() + frames[0].float().mul(255).round().byte().cpu().contiguous().numpy().tobytes()).hexdigest()}
    if w.fps not in (12.5, 25.):                                     # as 'Empty Latent' does it
        known[official.RATE] = w.fps
        official._made[w.T, tokens] = w.fps
    return {**known, "samples": many([video_latent, heard]), "noise_mask": many(masks), "magi2_still": w.still, "magi2_lead": max(0, -w.start), OWN: old, NOTES: notes}
