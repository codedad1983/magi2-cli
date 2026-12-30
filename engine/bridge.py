"""What 'MAGI-2 Home Bridge' does: a new part between two clips. Its first picture is the last of clip A, its last latent frames are the first pictures of clip B, and A's last seconds lie before it at a smaller size,
as in 'Continue Clip'. Decode then gives A, the new part and B. Without a clip B, the new part leads back to the start of A: a loop."""
import hashlib
import logging
import math
from dataclasses import dataclass

import torch

from . import continued as C, ear_vae, references as R
from .alisson import Own
from .inputs import FADE, STATS, _resample, fitted, wan
from .settings import SetupError
from ..nodes import WRONG_VAE, _empty_card, _part

log = logging.getLogger("MAGI-2 Home")
CLIPS, PART = RESULTS = "both clips and the new part", "only the new part"
RUN_UP = 9                                                           # pictures before clip B for the VAE, which looks only backwards


@dataclass
class Clip:
    """What is known of a clip after one look at it. video is read again for Decode: until then its frames would fill the RAM."""
    video: object
    fps: float
    count: int
    head: object                                                     # its first frames [n, H, W, 3]
    tail: object                                                     # C.End of its last ones
    sound: object                                                    # R.Sound, exactly as long as the pictures, or None

    @property
    def seconds(self):
        return self.count / self.fps


def look(video, audio, fps, first, last, name):
    """first, last: seconds at its beginning and its end that are kept."""
    heard, head, tail, count = [], [], [], 0
    fps = float(fps if isinstance(video, torch.Tensor) else video.get_frame_rate() if hasattr(video, "get_frame_rate") else video.get_components().frame_rate)
    for x in C.pieces(video, heard if audio is None else None):
        if count < math.ceil(first * fps) + 1:
            head.append(x)
        tail.append(x)
        count += len(x)
        while len(tail) > 1 and sum(map(len, tail[1:])) >= math.ceil(last * fps) + 1:
            del tail[0]
    if not count:
        raise SetupError(f"{name} has no pictures. Choose another file, or check what is connected.")
    if audio is not None:
        heard = [audio["waveform"], audio["sample_rate"]]
    sound = R.sound({"waveform": heard[0], "sample_rate": heard[1]}) if heard and heard[0].numel() else None
    return Clip(video, fps, count, torch.cat(head), C.End(torch.cat(tail), count), sound and R.Sound(C.whole(sound, count / fps), sound.sample_rate))


def first(count, fps, wanted, n):
    """Which of `count` frames are the first n at `wanted` frames per second. A shorter clip stands still at its end."""
    step = 1. if max(fps / wanted, wanted / fps) < C.NEAR else fps / wanted
    return [min(count - 1, math.floor(i * step + .5)) for i in range(n)]


def beginning(vae, pictures):
    """The first pictures [4 n, H, W, 3] of clip B -> (a latent frame of its first picture standing still, the n latent frames that hold them). The first latent frame of any video is one picture,
    so a run-up comes before them: the first picture, standing still."""
    latent, n = wan(vae, torch.cat([pictures[:1].expand(RUN_UP, -1, -1, -1), pictures])), len(pictures) // 4
    if latent.shape[1] != (RUN_UP - 1) // 4 + 1 + n:
        raise SetupError(WRONG_VAE)
    return latent[:, -n - 1:-n], latent[:, -n:]


def hear(sound, start, tokens):
    """The sound from second `start` on -> normalised latents [tokens, 64]. The encoder also hears what follows, and before the clip its first moment mirrored, so that it notices no cut."""
    wave, side = _resample(sound.waveform, sound.sample_rate, R.SOUND_HZ).expand(2, -1), C.HALO * 1024
    front = wave[:, 1:side + 1].flip(-1)
    front = torch.nn.functional.pad(front, (side - front.shape[-1], 0))
    wave = torch.cat([front, wave], -1)[:, round(start * R.SOUND_HZ):]
    wave, mm = wave[:, :2 * side + tokens * 1024], _empty_card()
    tokens = min(tokens, wave.shape[-1] // 1024 - C.HALO)
    if tokens < 1:
        return torch.zeros(0, 64)
    try:
        with torch.inference_mode():
            return ear_vae.encode(_part("ear_vae.pyt", "reads the sound"), STATS, wave, mm.get_torch_device(), interrupt=mm.throw_exception_if_processing_interrupted)[C.HALO:C.HALO + tokens].clone()
    finally:
        mm.soft_empty_cache()


def key(*pictures):
    """What the noise depends on besides the seed, see C.AFTER."""
    return hashlib.sha256(b"".join(x.float().mul(255).round().byte().cpu().contiguous().numpy().tobytes() for x in pictures)).hexdigest()


@dataclass(frozen=True)
class Between(Own):
    """The two clips, for Decode."""
    a: object = None                                                 # Clip
    b: object = None                                                 # Clip. The same as a: a loop
    new: int = 0                                                     # new frames, after the first one, which is a's last
    model_fps: float = 0.
    fit: str = "crop"
    match: bool = True
    result: str = CLIPS

    def finish(self, images, audio, fps):
        """images: all that the model made, with the end of a and the beginning of b."""
        a, b, loop = self.a, self.b, self.a is self.b
        H, W = images.shape[1:3]
        k = max(1, round(fps / self.model_fps))                      # the Refiner of MAGI-2-ComfyUI puts a frame between every two
        new = images[1:1 + k * self.new]
        if self.match:
            size = lambda x: fitted(x, W, H, self.fit)[0]
            even(new, size(a.tail.frames[-1:]), size(b.head[:1]), C.GROUP * k)
        new = new[C.at_rate(len(new), fps, a.fps)]
        rate, wave = audio["sample_rate"], audio["waveform"][0]
        starts, ends = (round(v * rate) for v in (1 / fps, 1 / fps + self.new / self.model_fps))       # of the new part in what the model made
        made, after = wave[:, starts:ends], wave[:, ends:ends + round(FADE * rate)]
        if self.result == PART:
            return self._out(new, made, rate)
        parts = [a, new] if loop else [a, new, b]
        frames = [range(len(new)) if x is new else C.at_rate(x.count, x.fps, a.fps) for x in parts]
        out, i = torch.empty((sum(map(len, frames)), H, W, 3), dtype=images.dtype), 0
        sound = torch.zeros(2, round(len(out) / a.fps * rate))
        for part, which in zip(parts, frames):
            at, to = (round(n / a.fps * rate) for n in (i, i + len(which)))
            if part is new:
                out[i:i + len(new)], piece = new, made[:, :to - at].clone()
                if not a.sound:                                      # silence, then the model's sound
                    fade(piece, None, rate)
            else:
                put(out[i:i + len(which)], part, which, W, H, self.fit)
                piece = _resample(part.sound.waveform, part.sound.sample_rate, rate).expand(2, -1)[:, :to - at].clone() if part.sound else torch.zeros(2, to - at)
                if part is b:                                        # in a loop, too: what comes before its first moment is the end of the new part
                    fade(piece, after, rate)
            sound[:, at:at + piece.shape[-1]] = piece[:, :sound.shape[-1] - at]
            i += len(which)
        log.info("Decode: %.2f s of the clip, %.2f s new%s.", a.seconds, len(new) / a.fps, "" if loop else f", {b.seconds:.2f} s of the next clip")
        return self._out(out, sound, rate)

    def _out(self, images, sound, rate):
        need = round(len(images) / self.a.fps * rate)
        sound = torch.nn.functional.pad(sound[:, :need], (0, max(0, need - sound.shape[-1])))
        return images, {"waveform": sound[None], "sample_rate": rate}, self.a.fps


def fade(sound, before, rate):
    """The start of a sound comes in softly, in place, while what the model made there goes out: neither value nor loudness jumps."""
    n = min(round(FADE * rate), sound.shape[-1])
    t = torch.arange(n) / max(1, n) * math.pi / 2
    sound[:, :n] *= t.sin()
    if before is not None:
        m = min(n, before.shape[-1])
        sound[:, :m] += before[:, :m] * t[:m].cos()


def put(out, clip, which, W, H, fit):
    """The frames of a clip with these rising numbers, at the new size, into out. Reads it piece by piece."""
    i = start = 0
    for x in C.pieces(clip.video):
        end = i
        while end < len(which) and which[end] < start + len(x):
            end += 1
        if end > i:
            out[i:end] = fitted(x[[n - start for n in which[i:end]]], W, H, fit)
        i, start = end, start + len(x)
    if 0 < i < len(out):                                             # a file with fewer frames than at the first look
        out[i:] = out[i - 1]


def even(new, before, after, group):
    """Gives the new frames, in place, the tones of the picture before them at their beginning and of the one after them at their end; on the way, the one passes into the other."""
    n, curves = len(new), []
    if not n:
        return
    end = C.match(after, new[-1])
    for i in range(min(group + 1, n)):                               # as in C.join: contrast rises within the first group and once more after it
        if i == group:
            before = new[i - 1:i].clone()
            C.bent(before, curves[-1])
            before = before[0]
        curves.append(C.match(before, new[i]))
    for i in range(n):
        t = i / max(1, n - 1)
        C.bent(new[i:i + 1], torch.lerp(curves[min(i, group, n - 1)], end, t * t * (3 - 2 * t)))
