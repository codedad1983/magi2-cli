"""The whole video is given to the sampler. Only the sound starts from noise that the model can change."""
import math

import torch
from torch.nn.functional import interpolate

from . import actual, ear_vae, references, settings
from .continued import pieces, steady
from .inputs import STATS, wan
from .layout import SHIFT, SOUND_SHIFT, clip_frames
from .loader import fewer_threads
from .. import nodes


def pictures(video, fps, longest_side, rate, check):
    """Read the video once. Keep only the small pictures at the model's rate, never the source sound."""
    video = steady(video)
    if not isinstance(video, torch.Tensor):
        if (hasattr(video, "_decode_frames") or hasattr(video, "pieces")) and hasattr(video, "get_frame_rate"):
            fps = video.get_frame_rate()
        else:
            parts = video.get_components()
            fps, video = parts.frame_rate, parts.images
    fps = float(fps)
    if not math.isfinite(fps) or fps <= 0:
        raise settings.SetupError("The video does not say how many frames it has per second. Connect its images to 'MAGI-2 Home New Sound' and set fps.")
    count, index, small = 0, 0, []
    for group in pieces(video, n=8):
        check()
        if group.ndim != 4 or group.shape[-1] != 3 or not all(group.shape[1:3]):
            raise settings.SetupError("What is connected to 'MAGI-2 Home New Sound' is no video. Connect 'Load Video', or the images from a decoder.")
        h, w = group.shape[1:3]
        scale = min(1., longest_side / max(w, h))
        size = tuple(max(1, round(d * scale / 16)) * 16 for d in (h, w))
        # Sample at the centre of each interval. Keep the final source frame for padding a partial interval.
        take = []
        while (at := math.floor((index + .5) * fps / rate)) < count + len(group):
            take.append(at - count)
            index += 1
        count += len(group)
        if len(group):
            x = group.movedim(-1, 1).float()
            if size != (h, w):
                x = interpolate(x, size=size, mode="bilinear", antialias=True)
            x = x.movedim(1, -1).cpu()
            if take:
                small.append(x[take])
            last = x[-1:]
    if not count:
        raise settings.SetupError("The video has no pictures. Choose another file, or check what is connected to video.")
    seconds = count / fps
    frames = 4 * (clip_frames(seconds, rate)[0] - 1) + 1
    small.append(last.expand(frames - index, -1, -1, -1))
    return torch.cat(small), seconds


def given(video, fps, longest_side, rate, vae, check, say):
    """Every frame at time zero in every step, in the same form that inputs.kept gives the sampler."""
    frames, seconds = pictures(video, fps, longest_side, rate, check)
    h, w = frames.shape[1:3]
    say(f"New Sound: {seconds:.3f} s, the model sees {w} x {h} at {rate:g} fps.")
    z = wan(vae, frames)
    if tuple(z.shape) != (48, (len(frames) + 3) // 4, h // 16, w // 16):
        raise settings.SetupError(nodes.WRONG_VAE)
    return {i: z[:, i:i + 1] for i in range(z.shape[1])}, seconds, w, h


def generate(home, model, positive, vae, video, seed, steps, fps, longest_side, model_fps, quality, ref_latents, node_id):
    from comfy import model_management as mm
    from comfy.utils import ProgressBar

    if getattr(vae, "latent_channels", 48) != 48:
        raise settings.SetupError(nodes.WRONG_VAE)
    file = nodes._part("ear_vae.pyt", "makes the sound")
    texts, rate = nodes._embeddings(positive), float(model_fps)
    check = mm.throw_exception_if_processing_interrupted
    for line in getattr(ref_latents, "notes", ()):
        settings.note(line)
    if model.get("small"):
        settings.changed("New Sound uses longest_side throughout. Small Steps is skipped because all pictures are given.")
    with torch.inference_mode(), fewer_threads():
        keep, seconds, w, h = given(video, fps, longest_side, rate, vae, check, nodes._say(node_id))
    # _begin adds STILL frames. Use the same length as Empty Latent, including the extra tick at 25 fps.
    duration = seconds + (rate == 25) / rate
    bar = ProgressBar(steps, node_id=node_id)
    with actual.timed(node_id):
        session, options = home._begin(model, duration, rate, steps, "auto", SHIFT, SOUND_SHIFT, node_id,
                                       width=w, height=h, quality=quality, refs=references.latents(ref_latents))
        made = session.run(texts, seed=[seed + i for i in range(len(texts))], frames=keep, check=check,
                           progress=lambda done, total, clean: bar.update_absolute(done, total), **options)
        report = home._end(session)
    sounds = [sound for _, sound in made]
    del keep, made
    tracks, notes = [], []
    mm = nodes._empty_card()
    try:
        with torch.inference_mode(), fewer_threads():
            for number, sound in enumerate(sounds, 1):
                check()
                wave = ear_vae.decode(file, STATS, sound, mm.get_torch_device(), interrupt=check)
                wave = wave[..., :round(seconds * references.SOUND_HZ)]
                peak = float(wave.abs().max())
                if not math.isfinite(peak):
                    raise FloatingPointError(f"New Sound: sound {number} is broken. Press Run again. If it happens again, delete ear_vae.pyt and press Download in 'Load Model'.")
                if peak > 1:
                    gain = .99 / peak
                    wave = wave * gain
                    line = f"Track {number}: peak {peak:.3f}. Lowered both channels by {-20 * math.log10(gain):.2f} dB to avoid clipping."
                    nodes._say(node_id)(line)
                    notes.append(line)
                tracks.append(dict(waveform=wave, sample_rate=references.SOUND_HZ))
    finally:
        mm.soft_empty_cache()
    return tracks, "\n".join([f"New Sound: {seconds:.3f} s at {references.SOUND_HZ} Hz.", *notes, report])
