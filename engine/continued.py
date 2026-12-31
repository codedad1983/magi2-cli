"""'MAGI-2 Home Continue Clip': a finished clip goes on. Its last picture is the first of the new clip. What came before it lies at half size on the same timeline, picture and sound: so movement, light
and voice go on. Decode then puts the new part behind the old one, which is not computed again."""
import hashlib
import logging
import math
from dataclasses import dataclass

import torch

from . import cuts, kept_inputs, references as R, seam
from .alisson import OWN, Own, Samples
from .inputs import FADE, INPUTS, NOTES, RATES, STATS, _resample, fitted, wan
from .report import Changed
from .settings import SetupError, changed
from .. import nodes
from ..nodes import STILL, _empty_card, _part, _say

log = logging.getLogger("MAGI-2 Home")
AREA = 1280 * 720                                                    # a larger clip is made smaller if no size is typed
GROUP = 4                                                            # frames in a latent frame
AFTER = "magi2_after"                                                # key in a LATENT: stands for the old clip's last picture. The noise depends on it too: with the noise that the old clip was made from, the model exaggerates every detail
PAST = "magi2_past"                                                  # key in a LATENT: what the model sees of the old clip at a smaller size
UNSEEN = .05                                                         # memory_scale: from this size down, the model only hears those seconds
LEVELS = 9                                                           # points of a tone curve
HALO = 16                                                            # sound tokens beside the given ones that the encoder also hears
NEAR = 1.06                                                          # 24 and 25 frames per second: taken one by one, a movement has no stutter


@dataclass(frozen=True)
class Before(Own):
    """The clip that goes on, for Decode. wave: the sound of the given part."""
    clip: object = None                                              # ComfyUI's VIDEO or its frames [n, H, W, 3]. A VIDEO is read again for Decode: until then its frames would fill the RAM
    count: int = 0                                                   # how many it has
    fps: float = 0.
    given: int = 0                                                   # frames at the beginning of the new clip that are the old one's
    new: int = 0                                                     # frames after them that the user asked for
    model_fps: float = 0.
    sound: object = None                                             # R.Sound of the whole old clip, or None
    fit: str = "crop"
    match: bool = True
    detail: float = 0.                                               # how much of the old clip's fine detail the new part takes over, see seam.py


class End:
    """The last frames of a clip, asked for by their numbers in the whole clip."""
    def __init__(self, frames, count):
        self.frames, self.count, self.size = frames, count, (frames.shape[2], frames.shape[1])

    def __getitem__(self, numbers):
        return self.frames[[max(0, i - self.count + len(self.frames)) for i in numbers]]


def pieces(video, sound=None, n=16):
    """The frames of a clip in pieces [up to n, H, W, 3], so that a long one never fills the RAM. video: frames or ComfyUI's VIDEO. sound: a list that gets [wave [channels, samples], sample rate] at the end."""
    if isinstance(video, torch.Tensor):
        yield from (x[..., :3] for x in video.split(n))
        return
    if hasattr(video, "pieces"):                                     # a clip on a larger canvas, see change_shape.py
        yield from video.pieces(sound, n)
        return
    if not hasattr(video, "_decode_frames"):                         # frames in a VIDEO, or a ComfyUI that reads files in one go
        parts = video.get_components()
        if sound is not None and parts.audio is not None:
            sound[:] = parts.audio["waveform"][0], parts.audio["sample_rate"]
        yield from (x[..., :3] for x in parts.images.split(n))
        return
    import av
    import numpy as np
    file, heard, some = video.get_stream_source(), [], []
    if hasattr(file, "seek"):
        file.seek(0)
    together = lambda: torch.from_numpy(np.stack(some)).float().div_(255 if some[0].dtype == np.uint8 else 1)
    with av.open(file, mode="r") as box:
        track = next((x for x in reversed(box.streams.audio) if x.codec_context is not None and x.sample_rate), None) if sound is not None else None
        for frame in video._decode_frames(box, box.streams.video[0], track, heard, type("Alpha", (), {"append": lambda self, x: None})()):
            some.append(frame)
            if len(some) == n:
                yield together()
                some = []
        if some:
            yield together()
        if heard:
            wave, length = np.concatenate(heard, 1), video.get_active_trim_window()[1]
            sound[:] = torch.from_numpy(wave[:, :int(length * track.sample_rate)] if length else wave), int(track.sample_rate)


class Steady:
    """A file whose frames don't come evenly, as a clip with an even rate: each frame stays as long as in the file. For pieces()."""
    def __init__(self, video, shown):
        self.video, self.shown = video, shown                        # shown: which frame of the file stands at each frame of this one

    def get_frame_rate(self):
        return R.EVEN

    def pieces(self, sound=None, n=16):
        seen = done = 0
        last = None
        for x in pieces(self.video, sound, n):
            end = done
            while end < len(self.shown) and self.shown[end] < seen + len(x):
                end += 1
            take = [i - seen for i in self.shown[done:end]]
            for k in range(0, len(take), n):
                yield x[take[k:k + n]]
            seen, done, last = seen + len(x), end, x[-1:].clone()
        while last is not None and done < len(self.shown):           # the file ends before its times do
            some = min(n, len(self.shown) - done)
            yield last.expand(some, -1, -1, -1)
            done += some

    def get_dimensions(self):
        return self.video.get_dimensions()

    def get_components(self):
        from fractions import Fraction
        from types import SimpleNamespace
        heard = []
        images = torch.cat(list(self.pieces(heard)))
        return SimpleNamespace(images=images, frame_rate=Fraction(int(R.EVEN)), metadata=None, audio={"waveform": heard[0][None], "sample_rate": heard[1]} if heard else None)


def steady(video):
    """The clip as it is, or as Steady if the frame rate of its file changes or is wrong: phones, browsers and screen recorders write such files, and their sound would leave the picture behind."""
    if isinstance(video, torch.Tensor) or hasattr(video, "pieces") or not hasattr(video, "get_stream_source") or not hasattr(video, "get_frame_rate"):
        return video
    shown = R._at_their_times(video, None, float(video.get_frame_rate()))
    if shown is None:
        return video
    log.info("The frame rate of the video changes, or its file gives a wrong one. Its frames are used at their real times: %.1f s.", len(shown) / R.EVEN)
    return Steady(video, shown)


def read(video, audio, fps, seconds):
    """(the End of the clip with its last seconds, its fps, R.Sound or None). video: ComfyUI's VIDEO or frames."""
    video, whole_sound, kept, count = steady(video), [], [], 0
    fps = float(fps if isinstance(video, torch.Tensor) else video.get_frame_rate() if hasattr(video, "get_frame_rate") else video.get_components().frame_rate)
    for x in pieces(video, whole_sound if audio is None else None):
        kept.append(x)
        count += len(x)
        while len(kept) > 1 and sum(map(len, kept[1:])) >= math.ceil(seconds * fps) + 1:
            del kept[0]
    if not count:
        raise SetupError("The clip to continue has no pictures. Choose another file, or check what is connected to video.")
    if audio is not None:
        try:
            whole_sound = [audio["waveform"], audio["sample_rate"]]
        except Exception as e:                                       # VideoHelperSuite reads the sound only now, and fails if its video has none
            log.info("audio: %s", e)
            changed("The input audio gives no sound: its video probably has none. The clip goes on without the old sound.")
    wave = whole_sound[0] if whole_sound else None
    return End(torch.cat(kept), count), fps, R.sound({"waveform": wave, "sample_rate": whole_sound[1]}) if wave is not None and wave.numel() else None


def size_for(w, h, width=0, height=0):
    """The size of the new clip, in steps of 16. 0: as the old one, at most 1280 x 720 in area."""
    if not width and not height:
        scale = min(1., math.sqrt(AREA / (w * h)))
        if scale == 1:
            return max(16, w // 16 * 16), max(16, h // 16 * 16)
        width, height = w * scale, h * scale
    else:
        width, height = width or height * w / h, height or width * h / w
    return tuple(max(16, round(v / 16) * 16) for v in (width, height))


def shape(w, h, count, fps, seconds, seen_seconds=0., width=0, height=0, model_fps=0.):
    """(width, height, its frames per second, given frames, new frames, latent frames) of the clip to compute. w, h, count, fps: of the old one."""
    rate = float(model_fps) or min((12.5, 25.), key=lambda f: abs(math.log(f / fps)))
    there = count if max(fps / rate, rate / fps) < NEAR else count / fps * rate                    # frames of the old clip, at the model's rate
    given = 4 * max(0, min(round((seen_seconds * rate - 1) / 4), int((there + 1e-6 - 1) // 4))) + 1
    new = max(1, math.ceil(seconds * rate - 1e-6))
    return *size_for(w, h, width, height), rate, given, new, math.ceil((given + new + STILL - 1) / 4) + 1


def last(count, fps, wanted, n):
    """Which of `count` frames are the last n at `wanted` frames per second. Both end at the same moment."""
    step = 1. if max(fps / wanted, wanted / fps) < NEAR else fps / wanted
    return [max(0, count - 1 - math.floor((n - 1 - i + .5) * step)) for i in range(n)]


def at_rate(count, fps, wanted):
    """Which of `count` frames to show at `wanted` frames per second, from the first on."""
    if abs(fps - wanted) < 1e-3:
        return list(range(count))
    return [min(count - 1, math.floor((i + .5) * fps / wanted)) for i in range(max(1, round(count * wanted / fps)))]


def whole(sound, seconds):
    """The sound of a clip, exactly as long as its pictures. Files often end a few hundredths too early: the last moment, mirrored, fills them. More than that is silence."""
    need, wave = round(seconds * sound.sample_rate), sound.waveform
    gap = need - wave.shape[-1]
    if 0 < gap <= min(.1 * sound.sample_rate, wave.shape[-1]):
        return torch.cat([wave, wave.flip(-1)[:, :gap]], -1)
    return wave[:, :need] if gap <= 0 else torch.nn.functional.pad(wave, (0, gap))


def hear(sound, seconds):
    """The last seconds of a sound -> normalised latents [n, 64]. The encoder hears what comes before them, and behind the end the last moment mirrored, so that it notices no cut."""
    wave = _resample(sound.waveform, sound.sample_rate, R.SOUND_HZ).expand(2, -1)
    n, side = round(seconds * R.SOUND_HZ), HALO * 1024
    tokens, front = n // 1024, min(HALO, (wave.shape[-1] - n) // 1024)
    wave = wave[:, wave.shape[-1] - n - front * 1024:]
    wave = torch.cat([wave, wave.flip(-1)[:, :side]], -1)
    return kept_inputs.sound(_part("ear_vae.pyt", "reads the sound"), STATS, wave)[front:front + tokens].clone()


_past = []                                                           # [(first given latent frame, past, False)] of the last clips, for samplers that pass only the latent itself on. With True: the last one, of a clip that ends in another


def remember(video, past, later=False):
    _past[:] = [((video[:, :, -1:] if later else video[:, :, :1]).clone(), past, later), *_past[:7]]


def found(refs, video):
    """with_past() for a sampler of ComfyUI. video: the latent it got, [n, 48, T, h, w]."""
    for frame, past, later in _past if getattr(refs, "before", None) is None else ():
        given = video[:1, :, -1:] if later else video[:1, :, :1]
        if frame.shape == given.shape and torch.allclose(frame, given.float().cpu(), atol=1e-3):
            return with_past(refs, {PAST: past})
    return refs


def with_past(refs, latent):
    """The references and, as the last of them, what the model sees of the old clip at a smaller size."""
    past = latent.get(PAST)
    if past is None:
        return refs
    old = refs or R.Latents()
    out = R.Latents([*old.audios, *past.audios], old.images, [*old.videos, *past.videos], [*old.audio_parents, *(len(old.videos) for _ in past.audios)], [*(old.video_fps or [12.5] * len(old.videos)), *past.video_fps],
                    [*(getattr(old, "keep", None) or [None] * (len(old.images) + len(old.videos))), *(getattr(past, "keep", None) or [None] * len(past.videos))])
    out.audio_normalized, out.before, out.soft = getattr(old, "audio_normalized", True), past.before, past.soft
    out.until, out.later = past.until, past.later
    out.pictures_after = getattr(old, "pictures_after", 0.)
    return out


def small_beginning(small, choices, frames, check, clip=None):
    """Small Steps: given parts of a clip are made smaller as the video that they are, not picture by picture. small: a Small and those before it. frames: {number: latent frame [48, 1, H, W]}.
    clip: the whole latent [48, T, H, W], for parts that don't begin at the clip's start."""
    from .small import leave_card, shrink
    vae = next(c.vae for c in choices if c.vae is not None)
    video = torch.cat([frames[i] for i in range(len(frames))], 1) if max(frames) < len(frames) else clip
    for one in small.chain():
        tiny = shrink(vae, video, *one.grid[1:], False, check)
        one.frames = {**one.frames, **{i: tiny[:, i:i + 1] for i in frames}}
    leave_card(vae)


def beginning(frames):
    """Those of the given latent frames that are a video, two or more in a row. A picture alone is none."""
    return {i: x for i, x in frames.items() if i - 1 in frames or i + 1 in frames}


def match(old, new):
    """[9, 3]: the curves (red, green, blue at nine levels from 0 to 1) that give the frame new [H, W, 3] the tones of the frame old, which shows nearly the same picture. The model likes harder contrast than most clips have.
    Compared in squares of 8 pixels; the more one differs, the less it counts, so what moves has no say."""
    squares = lambda x: torch.nn.functional.avg_pool2d(x.double().movedim(-1, 0)[None], 8, ceil_mode=True)[0].flatten(1).T            # [squares, 3]
    a, b, levels = squares(old), squares(new).clamp(0, 1), torch.linspace(0, 1, LEVELS, dtype=torch.float64)
    low = (b * (LEVELS - 1)).long().clamp_max(LEVELS - 2)
    part = b * (LEVELS - 1) - low
    share = [torch.zeros(len(b), LEVELS, dtype=b.dtype).scatter_(1, low[:, c:c + 1], 1 - part[:, c:c + 1]).scatter_(1, low[:, c:c + 1] + 1, part[:, c:c + 1]) for c in range(3)]
    bend = torch.diff(torch.eye(LEVELS, dtype=b.dtype), n=2, dim=0)
    calm = bend.T @ bend * len(b) / 240 + torch.eye(LEVELS, dtype=b.dtype) * len(b) / 240000      # a smooth curve; levels the picture doesn't have follow their neighbours
    weight, curve = torch.ones(len(b), 1, dtype=b.dtype), None
    for _ in range(12):
        curve = torch.stack([levels + torch.linalg.solve(m.T @ (m * weight) + calm, m.T @ (weight[:, 0] * (a[:, c] - b[:, c]))) for c, m in enumerate(share)], 1)
        off = torch.stack([m @ curve[:, c] for c, m in enumerate(share)], 1).sub(a).square().mean(1, keepdim=True).sqrt()
        weight = 1 / (1 + (off / (off.median() * 1.5 + 1e-3)) ** 2) ** 2
    if off.median() > .05:                                           # another scene
        curve = levels[:, None].expand(-1, 3)
    return curve.clamp(0, 1).cummax(0).values


def bent(images, curve):
    """Puts frames [n, H, W, 3] through the curves, in place."""
    curve = curve.to(images)
    for x in images:
        at = x.clamp(0, 1) * (LEVELS - 1)
        low = at.long().clamp_max(LEVELS - 2)
        x.copy_(curve.gather(0, low.view(-1, 3)).view_as(x).lerp_(curve.gather(0, low.view(-1, 3) + 1).view_as(x), at - low))


def join(own, images, audio, fps, say=None):
    """The old clip and what Decode made: its first own.given frames are the old ones again, then comes the new part. The result has the old clip's frame rate.
    say: tells the user when the new part begins with another shot. Its first pictures, if they still hold pieces of the old one, then become the first clean one. None: nothing is looked for."""
    n, H, W = own.count, *images.shape[1:3]
    k = max(1, round(fps / own.model_fps))                           # the Refiner of MAGI-2-ComfyUI puts a frame between every two
    given = k * (own.given - 1) + 1
    new = images[given:given + k * own.new]
    at = at_rate(len(new), fps, own.fps)
    out, i = torch.empty((n + len(at), H, W, 3), dtype=images.dtype), 0
    for x in pieces(own.clip):
        out[i:i + len(x)] = fitted(x, W, H, own.fit)
        i += len(x)
    unclean = cuts.another_shot(out[max(0, n - 2):n], new, GROUP * k) if say else None
    if unclean is not None:
        new[:unclean] = new[unclean]
        say("The new part begins with another shot. Another seed may keep the old one.")
    same = new[:0 if unclean is not None else cuts.same_shot(out[max(0, n - 2):n], new)] if own.match or own.detail else new       # behind a cut comes another shot: it has its own tones and detail
    if own.match and len(same):
        for i in range(min(GROUP * k + 1, len(same))):                   # the contrast rises within the first group and once more after it: a curve for each of these frames, the last one for all that follow
            curve = match(out[n - 1] if i < GROUP * k else same[i - 1], same[i])
            bent(same[i:i + 1] if i < GROUP * k else same[i:], curve)
        log.info("Decode: the new part gets the tones of the old one. Black, grey and white change by %s of 255.", ", ".join(f"{255 * (curve[k].mean().item() - k / (LEVELS - 1)):+.0f}" for k in (0, LEVELS // 2, LEVELS - 1)))
    if own.detail and len(same):
        seam.blend(out[max(0, n - 2):n], same, fps, strength=own.detail)
        seam.even(out[max(0, n - GROUP * k):n], same, fps, GROUP * k, strength=own.detail, device=seam.place(H, W, GROUP * k))
    for i, j in enumerate(at):
        out[n + i] = new[j]
    rate, wave, seconds = audio["sample_rate"], audio["waveform"][0], n / own.fps
    end, start = round(seconds * rate), round(given / fps * rate)
    before = _resample(whole(own.sound, seconds), own.sound.sample_rate, rate)[:, :end].expand(2, -1) if own.sound else torch.zeros(2, end)
    sound = torch.zeros(2, round(len(out) / own.fps * rate))
    sound[:, :before.shape[-1]] = before
    after = wave[:, start:start + sound.shape[-1] - end].clone()
    if not own.sound:                                                # silence, then the model's sound
        soft = min(round(FADE * rate), after.shape[-1])
        after[:, :soft] *= torch.linspace(0, 1, soft)
    sound[:, end:end + after.shape[-1]] = after
    log.info("Decode: %.2f s of the old clip, then %.2f s new.", seconds, len(at) / own.fps)
    return out, {"waveform": sound[None], "sample_rate": rate}, own.fps


class MAGI2HomeDecode(nodes.MAGI2HomeDecode):
    """Knows a continued clip."""
    def _sound_start(self, samples, rate, drop_last_frames):
        own = getattr(samples, "own", None)
        if drop_last_frames and isinstance(own, Before):
            return round(own.count / own.fps * rate)
        return 0

    def _decode_one(self, samples, vae, drop_last_frames, later=None):
        own = getattr(samples, "own", None)
        finish = getattr(own, "finish", None)                        # of an Own that puts old pictures or sounds back: finish(images, audio, fps) -> the same three
        if not isinstance(own, Before) and finish is None:
            return super()._decode_one(samples, vae, drop_last_frames, later)
        video, sound, fps, stats = samples
        made = super()._decode_one(Samples.of(video, sound, fps, stats, still=samples.still, lead=samples.lead if finish else 0, own=own if own.latent is not None and len(own.latent) else None), vae, drop_last_frames)
        return made if not drop_last_frames else finish(*made) if finish else join(own, *made, self._cuts)


class MAGI2HomeContinue:
    CATEGORY = "MAGI-2 Home"
    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("latent",)
    OUTPUT_TOOLTIPS = ("For latent_image of the sampler. 'MAGI-2 Home Decode' then gives the old and the new part as one clip.",)
    FUNCTION = "make"
    EXPERIMENTAL = True
    DESCRIPTION = "Experimental. Continues a clip with its movement, light and voice, or makes what happened before it: see 'where'. In the prompt, say what happens in the new part."

    @classmethod
    def INPUT_TYPES(cls):
        fit = INPUTS["frame_fit"]
        return {"required": {
            "video": ("VIDEO,IMAGE", {"tooltip": "The clip to continue, from 'Load Video' or 'MAGI-2 Home Decode'."}),
            "vae": ("VAE", {"tooltip": "The Wan 2.2 VAE: wan2.2_vae.safetensors."}),
            "seconds": ("FLOAT", {"default": 5.0, "min": 0.1, "max": 3600.0, "step": 0.1, "tooltip": "How much to add."}),
            "seen_seconds": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 3600.0, "step": 0.1, "advanced": True, "tooltip": "How many seconds of the clip the model sees at full size beside the new part. 1: movement goes on at the same speed. 0: only the last picture, or the first 8 frames if 'where' is before. More takes longer."}),
            "width": ("INT", {"default": 0, "min": 0, "max": 16384, "step": 16, "advanced": True, "tooltip": "0: as the clip, at most 1280 x 720 in area. The old part gets this size too."}),
            "height": ("INT", {"default": 0, "min": 0, "max": 16384, "step": 16, "advanced": True, "tooltip": "0: as the clip."}),
            "model_fps": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1000.0, "step": 0.5, "round": 0.001, "advanced": True, "tooltip": "Frames per second that the model makes. 0: 12.5 or 25, whichever is nearer to the clip's own. The finished clip keeps its own."}),
            "frame_fit": (fit[0], {**fit[1], "advanced": True, "tooltip": "What happens to the old part if the new size has another shape."}),
            "batch_size": ("INT", {"default": 1, "min": 1, "max": 4096, "advanced": True, "tooltip": "Several continuations to choose from."}),
            "match_colors": ("BOOLEAN", {"default": True, "advanced": True, "tooltip": "Gives the new part the brightness, contrast and colors of the old one, so that nothing jumps where they meet."}),
            "memory_seconds": ("FLOAT", {"default": 5.0, "min": 0.0, "max": 3600.0, "step": 0.5, "advanced": True, "tooltip": "How many more seconds of the clip the model hears, so that a voice changes less. memory_scale says whether it also sees them. 0: none. More takes longer."}),
            "memory_scale": ("FLOAT", {"default": 0.5, "min": UNSEEN, "max": 1.0, "step": 0.05, "round": 0.001, "advanced": True, "tooltip": "For memory_seconds: how large the model sees those seconds. 0.05: it only hears them. 0.5: half the width and height, for people or things that come back after a while."}),
        }, "optional": {
            "audio": ("AUDIO", {"tooltip": "The sound of a clip that comes as frames. Beside a video, it replaces the video's own."}),
            "fps": ("FLOAT", {"default": 12.5, "min": 1.0, "max": 240.0, "step": 0.01, "advanced": True, "tooltip": "Only for a clip that comes as frames."}),
            "memory_noise": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01, "round": 0.0001, "advanced": True, "tooltip": "A little noise on the smaller pictures of memory_seconds, and on a single given picture. 0: none."}),
            "memory_until": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05, "round": 0.0001, "advanced": True, "tooltip": "For memory_seconds: the part of the steps in which the model sees that part of the clip. 0.5: the first half, which decides movement and light. In all steps (1.0) it copies texture from the small pictures, and patterns appear."}),
            "match_detail": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05, "round": 0.001, "advanced": True, "tooltip": "Keeps the fine detail of the new part as strong as in the old one, so that no pattern appears where they meet. 0: off."}),
            "where": (["after", "before"], {"default": "after", "tooltip": "after: what happens next. before: what happened until then. The new part then comes in front and ends in the clip's first picture."}),
        }, "hidden": {"node_id": "UNIQUE_ID"}}

    def make(self, video, vae, seconds, seen_seconds=0., width=0, height=0, model_fps=0., frame_fit="crop", batch_size=1, match_colors=True, memory_seconds=5., memory_scale=.5, audio=None, fps=12.5, memory_noise=.08, memory_until=1., match_detail=0., where="after", node_id=None):    # without memory_until and match_detail: a workflow from before 2.8.3, which gives the same clip as then
        from comfy.latent_formats import Wan22
        from comfy.nested_tensor import NestedTensor
        from . import official
        say, notes = _say(node_id), []
        if where == "before":
            from . import earlier
            return (earlier.make(video, vae, seconds, seen_seconds, width, height, model_fps, frame_fit, batch_size, match_colors, memory_seconds, memory_scale, audio, fps, memory_noise, memory_until, match_detail, say),)
        clip = video
        frames, own_fps, sound = read(video, audio, fps, seen_seconds + memory_seconds + 1)
        count, (w, h) = frames.count, frames.size
        W, H, rate, given, new, T = shape(w, h, count, own_fps, seconds, seen_seconds, width, height, model_fps)
        k = (given - 1) // 4
        seen = fitted(frames[last(count, own_fps, rate, given)], W, H, frame_fit)
        past = self._past(vae, frames, own_fps, sound, W, H, rate, given, memory_seconds, memory_scale, frame_fit)
        del frames
        start = wan(vae, seen)
        if start.shape[1] != k + 1:
            raise SetupError(nodes.WRONG_VAE)
        heard, tail = None, None
        if sound is not None:
            if sound.channels > 2:
                notes.append(R.mixed("The clip's sound", sound.channels))
            exact = whole(sound, count / own_fps)
            tail, sound = exact[:, max(0, exact.shape[-1] - round(given / rate * sound.sample_rate)):], R.Sound(exact, sound.sample_rate)
            seconds_given = tail.shape[-1] / sound.sample_rate
            heard = hear(sound, seconds_given) if seconds_given * R.SOUND_HZ >= 1024 else torch.zeros(0, 64)
        own = Before(tail, sound.sample_rate if sound else 0, 0., heard, clip, count, own_fps, given, new, rate, sound, frame_fit, match_colors, match_detail)

        video, voice = torch.zeros(1, 48, T, H // 16, W // 16), torch.zeros(1, 64, official._sound(T, rate))
        masks = [torch.ones_like(x[:, :1]) for x in (video, voice)]
        video[:, :, :k + 1], masks[0][:, :, :k + 1] = Wan22().process_out(start[None]), 0
        if heard is not None and len(heard):
            voice[:, :, :len(heard)], masks[1][:, :, :len(heard)] = heard.T, 0
        many = lambda some: NestedTensor([x.repeat(batch_size, *[1] * (x.ndim - 1)) for x in some])
        change = "" if (W, H) == (w, h) else f" {w} x {h} -> {W} x {H}."
        sees = [f"its last {given / rate:.2f} s" if given > 1 else "its last picture"] + ([] if past is None or past.keep else [f"{past.before:.2f} s before that at {past.videos[0].shape[-1] * 16} x {past.videos[0].shape[-2] * 16}"])
        line = f"Continues a clip of {count / own_fps:.2f} s: the model sees {' and the '.join(sees)}{'' if sound else ', without sound,'}{f', hears the {past.before:.2f} s before that' if past is not None and past.keep else ''} and adds {new / rate:.2f} s at {rate:g} frames per second.{change}"
        known = {AFTER: hashlib.sha256(seen[-1].float().mul(255).round().byte().cpu().contiguous().numpy().tobytes()).hexdigest()}
        if past is not None:
            past.soft, past.until = memory_noise, memory_until
            known[PAST] = past
        remember(video, past)                                        # without a memory too: else found() gives this clip the memory of an earlier run from the same picture
        say(line)
        notes.append(("" if past is None else f"memory_seconds {memory_seconds:g}, memory_scale {memory_scale:g}, memory_noise {memory_noise:g}, memory_until {memory_until:g}, ") + f"match_colors {'on' if match_colors else 'off'}, match_detail {match_detail:g}")
        notes.append(Changed(line) if change and not width and not height else line)
        if rate not in (12.5, 25.):                                  # as 'Empty Latent' does it
            known[official.RATE] = rate
            official._made[T, voice.shape[2]] = rate
        return ({**known, "samples": many([video, voice]), "noise_mask": many(masks), "magi2_still": STILL, "magi2_lead": given, OWN: own, NOTES: notes},)

    @staticmethod
    def _past(vae, frames, fps, sound, W, H, rate, given, seconds, scale, fit):
        """What comes before the given part, up to its first frame, as Latents with before: the seconds from its start to the clip's."""
        there = last(frames.count, fps, rate, given + math.ceil(seconds * rate))[:1 - given or None]                  # up to the first given frame
        first = max((i for i, x in enumerate(there) if x == there[0]), default=0)                                    # a shorter clip: its first frame only once
        k = min(round(seconds * rate / 4), (len(there) - 1 - first) // 4)
        if k < 1:
            return None
        if scale <= UNSEEN:                                          # only their sound. Pictures of a few points are no help, and they left coloured patches in the first half second of the new part
            if sound is None:
                return None
            out = R.Latents(videos=[torch.zeros(48, k + 1, 1, 1)], video_fps=[rate], keep=[torch.zeros(0, dtype=torch.int64)])
        else:
            small = lambda x: max(16, round(x * scale / 16) * 16)
            pick = fitted(frames[there[-4 * k - 1:]], W, H, fit)
            out = R.Latents(videos=[wan(vae, fitted(pick, small(W), small(H), "stretch")).cpu()], video_fps=[rate])
        out.before = 4 * k / rate
        if sound is not None:
            end = frames.count / fps - given / rate
            exact = whole(sound, frames.count / fps)[:, :round(end * sound.sample_rate)]
            out["ref_audios"], out["audio_parents"] = [hear(R.Sound(exact, sound.sample_rate), min(out.before, exact.shape[-1] / sound.sample_rate)).cpu()], [0]
        return out


NODE_CLASS_MAPPINGS = {"MAGI2HomeContinue": MAGI2HomeContinue, "MAGI2HomeDecode": MAGI2HomeDecode}
NODE_DISPLAY_NAME_MAPPINGS = {"MAGI2HomeContinue": "MAGI-2 Home Continue Clip", "MAGI2HomeDecode": "MAGI-2 Home Decode"}
