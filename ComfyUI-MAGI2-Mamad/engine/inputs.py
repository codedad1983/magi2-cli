"""What a clip can start from besides its text: a first and a last picture, a sound of the user's own, and references.
The two reference nodes are here, and what 'MAGI-2 Home Sampler' does with its pictures and its sound."""
import functools
import logging
import math

import torch

from . import give_back, kept_inputs, references as R
from .alisson import OWN, Own, frame_size
from .report import Changed
from .settings import SetupError
from ..nodes import DIRECT_BYTES, HERE, NEEDS_VAE, WRONG_VAE, _empty_card, _is_picture, _part, _say

log = logging.getLogger("MAGI-2 Home")
FADE = .03                                                           # seconds from the end of the user's own sound into the model's
RATES = 44100, 48000, 64000, 88200, 96000, 32000, 24000, 22050, 16000, 12000, 11025, 8000       # that an MP4 with AAC can hold
NOTES = "magi2_notes"                                                # in a LATENT: lines for the sampler's report
STATS = HERE / "engine" / "audio_latent_stats.safetensors"


def wan(vae, frames, ready=lambda: None):
    """Frames [T, H, W, 3] from 0 to 1 -> normalised latent [48, t, H / 16, W / 16]. Those that were encoded before come from the disk, see kept_inputs.py. ready: called before the VAE works."""
    from comfy.latent_formats import Wan22
    from comfy.model_management import throw_exception_if_processing_interrupted as check
    from .frames import encode

    def make(whole):
        ready()
        latent = encode(vae, frames, check, whole)
        if latent.ndim != 5 or latent.shape[1] != 48:
            raise ValueError(WRONG_VAE)
        return Wan22().process_in(latent.float().cpu())[0]
    return kept_inputs.pictures(vae, frames, make)


def scaled(pictures, width, height, how):
    """Pictures [n, 3, H, W] at another size. how: crop what is too much, pad with black, or stretch."""
    from comfy.utils import common_upscale
    if how != "pad":
        if len(pictures) < 2:
            return common_upscale(pictures, width, height, "lanczos", "center" if how == "crop" else "disabled")
        return torch.cat(R.each(lambda one: common_upscale(one, width, height, "lanczos", "center" if how == "crop" else "disabled"), pictures.split(1)))
    h, w = pictures.shape[2:]
    scale = min(width / w, height / h)
    inner = common_upscale(pictures, max(1, round(w * scale)), max(1, round(h * scale)), "lanczos", "disabled")
    out = torch.zeros(len(pictures), 3, height, width)
    top, left = (height - inner.shape[2]) // 2, (width - inner.shape[3]) // 2
    out[:, :, top:top + inner.shape[2], left:left + inner.shape[3]] = inner
    return out


def fitted(frames, width, height, how="crop"):
    """Pictures [n, H, W, 3] at the clip's size. Up to 15 pixels too many are cut off without scaling, so nothing gets softer."""
    h, w = frames.shape[1:3]
    if how == "crop" and 0 <= w - width < 16 and 0 <= h - height < 16:
        top, left = (h - height) // 2, (w - width) // 2
        return frames[:, top:top + height, left:left + width]
    return frames if (w, h) == (width, height) else scaled(frames.movedim(-1, 1), width, height, how).movedim(1, -1)


def latent_frame(name, frame, vae, width, height, how, say, notes=None):
    """A picture -> [48, 1, height / 16, width / 16], normalised. Encoded frames of the other MAGI-2 packs pass through.
    The first latent frame stands for one frame of the clip, every other for four: so a last frame is encoded as the end of a still video. notes: a list that gets lines for the report."""
    if not _is_picture(frame):
        return frame
    if vae is None:
        raise ValueError(NEEDS_VAE)
    h, w = frame.shape[1:3]
    picture = scaled(R.coloured(frame[:1])[:, :, :, :3].movedim(-1, 1), width, height, how)
    more = f" Only the first of {len(frame)} pictures is used." if len(frame) > 1 else ""
    say(f"{name}: {w} x {h} -> {width} x {height} ({how}).{more}")
    if more and notes is not None:
        notes.append(Changed(f"{name}:{more}"))
    picture = picture.movedim(1, -1)
    return wan(vae, picture if name == "first_frame" else picture.expand(9, -1, -1, -1))[:, -1:]


def guide(audio, seconds, say, before=0., notes=None):
    """The user's own sound -> an Own, with its normalised latents as loud as it is. before: seconds of silence in front of it. notes: a list that gets lines for the report."""
    track = R.sound(audio)
    longest = R.LONGEST if seconds < R.LONGEST + 1 else seconds
    new = R.fit_sound(track, None, longest)
    if before:
        new = torch.nn.functional.pad(new, (round(before * R.SOUND_HZ), 0))
    latent = kept_inputs.sound(_part("ear_vae.pyt", "reads the sound"), STATS, new)
    rest = " The rest of it is not used." if track.seconds > seconds + .1 else " The model makes the sound after it." if track.seconds < seconds - .1 else ""
    say(f"guide_audio: {track.seconds:.1f} s at {track.sample_rate} Hz -> 44100 Hz, for a clip of {seconds:.1f} s.{rest}")
    if notes is not None:
        notes += [R.mixed("guide_audio", track.channels)] * (track.channels > 2)
        notes += [f"guide_audio runs {track.seconds:.1f} s and the clip {seconds:.1f} s.{rest}"] * (track.seconds > seconds + .1)
    return Own(track.waveform[:, :math.ceil(longest * track.sample_rate)].clone(), track.sample_rate, before, latent)      # a copy: the whole of a long file would stay in RAM


def _resample(wave, old, new):
    from scipy.signal import resample_poly
    same = math.gcd(old, new)
    return wave if old == new else torch.from_numpy(resample_poly(wave.float().numpy(), new // same, old // same, axis=-1).copy()).float()


def own_sound(own, sound, wave, end):
    """Lays the user's own sound over the decoded one. own: of the Samples. sound: their latents [tokens, 64]. wave: those decoded, [1, 2, samples] at 44.1 kHz. end: second of the wave at which the clip ends.
    Returns (wave, its sample rate). The rate is that of the user's sound, so none of its samples is changed: 'Create Video' takes any rate, and 'Save Video' writes the sound with the rate it gets.
    44.1 kHz instead if an MP4 can't hold the user's rate, or if it is lower and the model goes on after it, whose sound would get dull."""
    if own is None:
        return wave, 44100
    if not own or not own.still_in(sound):
        log.warning("Decode: " + ("the sound was changed after 'Empty Latent', so you hear the changed sound, not the original from guide_audio." if own else
                                  "the original of the given sound did not come along with this clip, so you hear what the model's decoder makes of it."))
        return wave, 44100
    rate = own.rate if own.rate in RATES and (own.rate >= 44100 or own.before + own.wave.shape[-1] / own.rate > end - .1) else 44100
    mine, out = _resample(own.wave, own.rate, rate).expand(2, -1), _resample(wave.float().cpu(), 44100, rate).clone()
    a, b, n = (round(own.before * rate), round(own.before * rate) + mine.shape[-1], round(FADE * rate))
    out[..., :a] = 0                                                 # the silence in front of it was given too
    part = out[..., a:b]
    part[:] = mine[:, :part.shape[-1]]
    rest = out[..., b:b + min(n, mine.shape[-1])]                    # the user's sound is over: its last moment, mirrored, fades out while the model's fades in. Neither the value nor the loudness jumps
    if rest.shape[-1]:
        t = torch.arange(rest.shape[-1]) / n * math.pi / 2
        rest[:] = mine.flip(-1)[:, :rest.shape[-1]] * t.cos() + rest * t.sin()
    log.info("Decode: %s is your own sound, %s.", "all of it" if b / rate >= end - .001 else f"{mine.shape[-1] / rate:.1f} s of {end - own.before:.1f} s", "unchanged" if rate == own.rate else f"brought from {own.rate} to {rate} Hz")
    return out, rate


INPUTS = {                                                           # of 'MAGI-2 Home Empty Latent', all optional
    "first_frame": ("IMAGE,MAGI2_FRAME,MAGI2_FIRST_FRAME", {"tooltip": "Experimental. The clip starts with this picture."}),
    "last_frame": ("IMAGE,MAGI2_FRAME", {"tooltip": "Experimental. The clip ends just before this picture, so another clip can start from it. It works better together with first_frame."}),
    "guide_audio": ("AUDIO", {"tooltip": "Experimental. Your own sound for the clip: the model makes the video to it, and 'MAGI-2 Home Decode' gives it back unchanged. If it is shorter than the clip, the model makes the rest. For a voice to imitate, use 'MAGI-2 Home Reference'."}),
    "vae": ("VAE", {"tooltip": "The Wan 2.2 VAE. Needed when first_frame or last_frame is a picture."}),
    "frame_fit": (["crop", "pad", "stretch"], {"default": "crop", "tooltip": "For a first or last picture of another shape than the clip. crop: cuts off what is too much. pad: adds black borders. stretch: distorts it."}),
}
REFS = {"ref_latents": ("MAGI2_REF_LATENTS", {"tooltip": "From 'MAGI-2 Home Encode References'. Give 'MAGI-2 Home Text Encode' the same references. All clips of a batch share them."})}      # of the samplers


def put_in(latent, seconds, node_id=None, first_frame=None, last_frame=None, frame_fit="crop", guide_audio=None, vae=None):
    """An empty LATENT of video and sound -> the same with the given pictures and sound in it, and with a noise mask that keeps them."""
    from comfy.latent_formats import Wan22
    from comfy.nested_tensor import NestedTensor
    from .official import RATE, clip_fps
    if first_frame is None and last_frame is None and guide_audio is None:
        return latent
    video, sound = (x.clone() for x in latent["samples"].unbind())
    notes = list(latent.get(NOTES, ()))
    new, say, pictures = [torch.ones_like(x[:, :1]) for x in (video, sound)], _say(node_id), ((0, "first_frame", first_frame), (-1, "last_frame", last_frame))
    if video.shape[2] < 2 and first_frame is not None and last_frame is not None:
        notes.append(Changed("last_frame is left out: the clip is too short for a first and a last frame."))
        pictures = pictures[:1]
    for i, name, frame in pictures:
        if frame is not None:
            frame = latent_frame(name, frame, vae, video.shape[4] * 16, video.shape[3] * 16, frame_fit, say, notes)
            frame_size(name, frame, video.shape[4] * 16, video.shape[3] * 16)
            video[:, :, i], new[0][:, :, i] = Wan22().process_out(frame.float().cpu()[None])[:, :, 0], 0          # as ComfyUI's own latents
    if guide_audio is not None:
        own = guide(guide_audio, seconds, say, latent.get("magi2_lead", 0) / clip_fps(video.shape[2], sound.shape[2], latent.get(RATE)), notes)
        latent, given = {**latent, OWN: own}, own.latent[:sound.shape[2]]
        sound[:, :, :len(given)], new[1][:, :, :len(given)] = given.T, 0
    return {**latent, "samples": NestedTensor([video, sound]), "noise_mask": NestedTensor(new), **({NOTES: notes} if notes else {})}


def kept(mask, video=None, sound=None):
    """What the noise masks of video and sound keep in the first clip of a batch: ({number: latent frame}, the sound [n, 64] up to its last given token, or None).
    Tokens in between that the model shall make are NaN. None if they ask for something else, such as a part of a picture: then ComfyUI's sampler has to lead."""
    rows = mask[0][0].movedim(1, 0).flatten(1)
    keep, new = ((rows == v).all(1) for v in (0, 1))
    still, free = ((mask[1][0] == v).all(0) for v in (0, 1))
    if not bool((keep | new).all() and (still | free).all()):
        return None
    n = int(still.nonzero().max()) + 1 if still.any() else 0
    if video is None:
        return True
    return {i: video[0, :, i:i + 1] for i in keep.nonzero().flatten().tolist()}, torch.where(still, sound[0], torch.nan)[:, :n].T.contiguous() if n else None


NOTHING = "References: none, because nothing is connected to the node."


class MAGI2HomeReference:
    CATEGORY = "MAGI-2 Home"
    RETURN_TYPES = ("MAGI2_REFERENCES",)
    RETURN_NAMES = ("references",)
    OUTPUT_TOOLTIPS = ("For the next 'MAGI-2 Home Reference', for 'MAGI-2 Home Text Encode' and for 'MAGI-2 Home Encode References'.",)
    FUNCTION = "add"
    DESCRIPTION = "Experimental. Adds something the clip should follow: a person, an object, a place, a style, a movement or a voice. Several of these nodes in a row become ref_1, ref_2 and so on; 'MAGI-2 Home References' takes them all in one node."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}, "optional": {
            "references": ("MAGI2_REFERENCES,MAGI2_REF_SPEC", {"tooltip": "The references before this one."}),
            "image": ("IMAGE", {"tooltip": "Name the picture in the prompt, such as ref_1, and say what to keep of it. Hard cuts happen: try several seeds. Every picture of a batch is a reference of its own."}),
            "video": ("VIDEO,IMAGE", {"tooltip": "The clip follows its movements, but can lose them after a sudden change of direction. 2 to 30 s, from 'Load Video', or as frames with the fps below."}),
            "audio": ("AUDIO", {"tooltip": "A voice or another sound, 2 to 30 s. Beside a video, it replaces the video's own sound."}),
            "fps": ("FLOAT", {"default": 12.5, "min": 0.01, "max": 1000.0, "step": 0.01, "advanced": True, "tooltip": "Frames per second of a video that comes as frames."}),
            "video_sound": ("BOOLEAN", {"default": True, "advanced": True, "tooltip": "Also use the sound inside the video."}),
            "too_long": (["stop", "cut"], {"default": "stop", "advanced": True, "tooltip": "The model was made for at most 30 s of a video or sound. stop: a longer one is used whole, and a notice says so. cut: only its first 30 s are used."}),
        }, "hidden": {"node_id": "UNIQUE_ID"}}

    def add(self, references=None, image=None, video=None, audio=None, fps=12.5, video_sound=True, too_long="stop", node_id=None):
        if image is None and video is None and audio is None:
            from .settings import changed
            changed(NOTHING)
        return (R.add(R.bundle(references), image, video, audio, fps, video_sound, too_long == "cut", _say(node_id)),)


class MAGI2HomeEncodeReferences:
    CATEGORY = "MAGI-2 Home"
    RETURN_TYPES = ("MAGI2_REF_LATENTS",)
    RETURN_NAMES = ("ref_latents",)
    OUTPUT_TOOLTIPS = ("For 'ref_latents' of a MAGI-2 Home sampler, or of 'MAGI-2 Home for KSampler'.",)
    FUNCTION = "encode"
    DESCRIPTION = "Prepares the references for the sampler. Connect the same references to 'MAGI-2 Home Text Encode'."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "references": ("MAGI2_REFERENCES,MAGI2_REF_SPEC", {"tooltip": "From 'MAGI-2 Home References', or from the last 'MAGI-2 Home Reference'."}),
            "vae": ("VAE", {"tooltip": "The Wan 2.2 VAE: wan2.2_vae.safetensors."}),
            "video_scale": ("FLOAT", {"default": 1.0, "min": 0.01, "max": 100.0, "step": 0.05, "round": 0.001, "tooltip": "Size of the reference videos. 1: the size the model was made for, at most 896 x 512 pixels in area. 0.5: a quarter of the area, so faster steps and less detail."}),
            "image_scale": ("FLOAT", {"default": 1.0, "min": 0.01, "max": 100.0, "step": 0.05, "round": 0.001, "tooltip": "Size of the reference pictures. 1: about 1 megapixel. 0.5: a quarter of the area, so faster steps and less detail."}),
            "longest_side": ("INT", {"default": 0, "min": 0, "max": 16384, "step": 16, "advanced": True, "tooltip": "The most pixels on the long side of a video or picture. 0: no limit."}),
            "video_fps": ("FLOAT", {"default": 12.5, "min": 0.01, "max": 1000.0, "step": 0.5, "round": 0.001, "advanced": True, "tooltip": "Frames taken from every second of a reference video. 12.5 is what the model was made for. Fewer are faster to compute, but quick movements get lost. Other values work only with the samplers of these nodes."}),
            "image_fit": (["pad", "crop", "stretch"], {"default": "pad", "advanced": True, "tooltip": "How a picture gets one of the model's 14 shapes. pad: black around it, as Sand.ai's own code does."}),
            "loudest": ("FLOAT", {"default": -31.0, "min": -200.0, "max": 0.0, "step": 1.0, "advanced": True, "tooltip": "How loud a reference sound may be on average, in dB. Louder ones are turned down to it. -31 is Sand.ai's own value. 0: none is turned down."}),
        }, "optional": {
            "detail": (list(R.DETAIL), {"default": R.DETAIL[0], "tooltip": "all: pictures and videos are used whole. leave out what looks alike: without smooth areas, black borders and what a video repeats, so the steps are shorter. Sounds stay whole."}),
            "leave_out": ("FLOAT", {"default": R.LEAVE_OUT, "min": 0.0, "max": 0.95, "step": 0.05, "round": 0.001, "advanced": True, "tooltip": "For 'leave out what looks alike': the most that goes, as a share of each picture and video. 0.5: half. Where less looks alike, less goes."}),
            "pictures_after": ("FLOAT", {"default": 0.1, "min": 0.0, "max": 1.0, "step": 0.05, "round": 0.0001, "advanced": True, "tooltip": "The part of the steps before the model sees the reference pictures. 0.1: it sees them in every step of 8 but the first, so that the clip doesn't begin with one of them for a moment. 0: from the first step on. Reference videos and sounds are there in every step."}),
        }, "hidden": {"node_id": "UNIQUE_ID"}}

    def encode(self, references, vae, video_scale=1., image_scale=1., longest_side=0, video_fps=12.5, image_fit="pad", loudest=-31., detail=R.DETAIL[0], leave_out=R.LEAVE_OUT, pictures_after=0., node_id=None):    # without the last one: a workflow from before 2.9.1
        from comfy import model_management as mm
        from comfy.utils import ProgressBar
        references, say = R.bundle(references), _say(node_id)
        if not references.groups:                                    # the node before says so
            return (R.Latents(),)
        R.check(references.groups)
        ready, bar = functools.cache(_empty_card), ProgressBar(len(references.groups), node_id=node_id)              # the card is emptied once, and only if something has to be encoded

        def heard():                                                 # the sound's encoder comes beside the VAE, outside of ComfyUI's memory manager
            give_back.make_room(ready(), DIRECT_BYTES, mm.get_torch_device())

        def step():
            mm.throw_exception_if_processing_interrupted()
            bar.update(1)

        try:
            with torch.inference_mode():
                result = R.encode(references, lambda frames: wan(vae, frames, ready), lambda wave: kept_inputs.sound(_part("ear_vae.pyt", "reads the sound"), STATS, wave, heard), step, say, image_scale, video_scale, longest_side, image_fit, loudest or None, video_fps, R.share(detail, leave_out))
            result.pictures_after = pictures_after
            say(f"All references: {R.count(result):,} tokens")
            return (result,)
        finally:
            mm.soft_empty_cache()


NODE_CLASS_MAPPINGS = {"MAGI2HomeReference": MAGI2HomeReference, "MAGI2HomeEncodeReferences": MAGI2HomeEncodeReferences}
NODE_DISPLAY_NAME_MAPPINGS = {"MAGI2HomeReference": "MAGI-2 Home Reference", "MAGI2HomeEncodeReferences": "MAGI-2 Home Encode References"}
