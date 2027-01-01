"""'MAGI-2 Home Join Clips': the last step of a film. Clips from any program, one behind the other, in one video."""
import logging
import os
import uuid
from fractions import Fraction

import numpy as np
import torch
from comfy_api.latest import InputImpl, io

from .engine import join as J, system
from .engine.continued import pieces
from .engine.inputs import fitted
from .engine.settings import SetupError
from .nodes import _say

log = logging.getLogger("MAGI-2 Home")

MOST = 64
FITS = "pad", "crop"


class Clip:
    """What the film needs to know of a clip: count, fps, rate of its sound (0: none), size. frames() and sound() read it."""
    def __init__(self, video, fps, audio=None):
        self.file, images = None, video
        if hasattr(video, "_decode_frames"):
            crop = getattr(video, "get_active_crop_rect", lambda: None)()
            f = self.file = J.Film(video.get_stream_source(), tuple(map(float, video.get_active_trim_window())), crop is None)
            self.count, self.fps, self.rate = f.count, f.fps, f.rate
            self.frames, self.sound, self.size = f.frames, f.sound, (f.look.width, f.look.height)
            if f.turn and crop is None:
                self.frames, self.size = f.upright, self.size[::-1] if f.turn % 2 else self.size
            elif not f.straight:
                self.frames, self.size = (lambda: self.bytes(pieces(video, None, 4))), tuple(video.get_dimensions())
        else:
            if not isinstance(video, torch.Tensor):
                parts = video.get_components()
                images, fps, audio = parts.images, parts.frame_rate, parts.audio if audio is None else audio
            self.count, self.fps, self.size = len(images), rate_of(fps), (images.shape[2], images.shape[1])
            self.frames = lambda: self.bytes(images.split(4))
            self.rate, self.sound = 0, lambda: None
        if audio is not None:
            self.rate = int(audio["sample_rate"])
            self.sound = lambda: (audio["waveform"][0].detach().float().cpu().numpy()[:2], self.rate)

    @staticmethod
    def bytes(parts):
        for x in parts:
            yield from x[..., :3].float().clamp(0, 1).mul(255).round().byte().cpu().numpy()


def rate_of(fps):
    return Fraction(fps).limit_denominator(1001)


def size_of(first, width, height, even):
    w, h = first
    if width or height:
        w, h = width or round(height * w / h), height or round(width * h / w)
    return (max(2, w // 2 * 2), max(2, h // 2 * 2)) if even else (max(1, w), max(1, h))


def fitter(size, look, how):
    """Brings a frame to the film's size. One that has it already, and the film's way to store it, stays as it is."""
    def fit(frame):
        if not isinstance(frame, np.ndarray):
            if look and (frame.width, frame.height, frame.format.name, int(frame.colorspace or 0), int(frame.color_range or 0)) == (*size, look.format, look.space, look.range):
                return frame
            frame = J.rgb(frame)
        if (frame.shape[1], frame.shape[0]) == size:
            return frame
        x = fitted(torch.from_numpy(np.array(frame))[None].float() / 255, *size, how)
        return x[0].clamp(0, 1).mul(255).round().byte().numpy()
    return fit


def of_folder(folder):
    """The videos of a folder. Without a full path it lies in ComfyUI's output or input folder."""
    folder = folder.strip().strip('"')
    if not folder:
        return []
    import folder_paths
    path = next((p for p in (os.path.expanduser(folder), *(os.path.join(base, folder) for base in (folder_paths.get_output_directory(), folder_paths.get_input_directory()))) if os.path.isabs(p) and os.path.isdir(p)), None)
    if path is None:
        raise SetupError(f"There is no folder {folder}.")
    found = J.in_folder(path)
    if not found:
        raise SetupError(f"There are no videos in {folder}.")
    return found


class MAGI2HomeJoinClips(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        wire = io.MultiType.Input("clip", types=[io.Video, io.Image])
        return io.Schema(
            node_id="MAGI2HomeJoinClips", display_name="MAGI-2 Home Join Clips", category="MAGI-2 Home/Edit", is_input_list=True,
            description="Joins clips, from any program, into one film. Connect 'Save Video'.",
            inputs=[io.Autogrow.Input("clips", template=io.Autogrow.TemplateNames(wire, names=[f"clip_{i}" for i in range(1, MOST + 1)], min=0), tooltip="In the film's order. A new slot appears when the last one is connected. The first clip decides size and frame rate."),
                    io.String.Input("folder", default="", placeholder="A folder of clips", tooltip="All videos of this folder, in the order of their names, after the connected clips. A full path, or a folder in ComfyUI's output or input folder."),
                    io.Combo.Input("transition", options=list(J.TRANSITIONS), default=J.CUT, tooltip="dissolve: the clips overlap, so the film gets shorter by each transition."),
                    io.Float.Input("seconds", default=0.5, min=0.0, max=60.0, step=0.1, tooltip="How long a dissolve or through black takes, at most half of the shorter clip. Not used with cut."),
                    io.Combo.Input("frame_fit", options=list(FITS), default="pad", tooltip="For clips of another shape. pad: black bars. crop: fills the picture."),
                    io.Boolean.Input("same_loudness", default=True, tooltip="All clips as loud as the first one with sound."),
                    io.Combo.Input("quality", options=list(J.QUALITIES), default=J.HIGH, tooltip="high: plays everywhere. lossless: a large file for further editing."),
                    io.String.Input("cut_start", default="", advanced=True, placeholder="0.5, 0, 1", tooltip="Seconds to cut off at the start of each clip. One number: for all clips."),
                    io.String.Input("cut_end", default="", advanced=True, placeholder="0.5, 0, 1", tooltip="Seconds to cut off at the end of each clip. One number: for all clips."),
                    io.Float.Input("sound_fade", default=0.02, min=0.0, max=5.0, step=0.01, advanced=True, tooltip="For 'cut': seconds in which one sound passes into the next, against clicks. 0: off."),
                    io.Int.Input("width", default=0, min=0, max=16384, step=2, advanced=True, tooltip="0: that of the first clip."),
                    io.Int.Input("height", default=0, min=0, max=16384, step=2, advanced=True, tooltip="0: that of the first clip."),
                    io.Float.Input("film_fps", default=0.0, min=0.0, max=1000.0, step=0.01, advanced=True, tooltip="Frames per second of the film. 0: those of the first clip."),
                    io.Float.Input("fps", default=12.5, min=0.1, max=1000.0, step=0.01, advanced=True, tooltip="Only for clips that come as frames. Connect 'fps' of 'MAGI-2 Home Decode'."),
                    io.Audio.Input("audio", optional=True, tooltip="The sound of clips that come as frames.")],
            outputs=[io.Video.Output(display_name="video", tooltip="For 'Save Video'.")],
            hidden=[io.Hidden.unique_id])

    @classmethod
    def fingerprint_inputs(cls, folder=None, **more):
        """New or changed files in the folder make a new film."""
        try:
            return [hash((os.path.basename(p), os.stat(p).st_mtime_ns, os.stat(p).st_size)) for p in of_folder((folder or [""])[0] or "")]
        except (OSError, SetupError):
            return float("nan")

    @classmethod
    def execute(cls, folder, transition, seconds, frame_fit, same_loudness, quality, cut_start, cut_end, sound_fade, width, height, film_fps, fps, clips=None, audio=None):
        import folder_paths
        from comfy import model_management as mm
        from comfy.utils import ProgressBar
        transition, quality = transition[0], quality[0]
        clips = clips or {}
        found = [x for name in sorted(clips, key=lambda n: int(n.rsplit("_", 1)[1])) for x in (clips[name] if isinstance(clips[name], (list, tuple)) else [clips[name]]) if x is not None]
        own, names = len(found), of_folder(folder[0])
        found += [InputImpl.VideoFromFile(p) for p in names]
        if not found:
            raise SetupError("Connect at least one clip, or name a folder of clips.")
        audio, turn = [x for x in audio or [] if x is not None], 0
        films, out_of, stay = [], [], []
        for i, x in enumerate(found):
            mm.throw_exception_if_processing_interrupted()
            loose = isinstance(x, torch.Tensor)
            try:
                films.append(Clip(x, fps[min(turn, len(fps) - 1)], audio[turn] if loose and turn < len(audio) else None))
            except (OSError, ValueError) as error:
                if i < own or not films and i + 1 == len(found):     # a connected one, or nothing is left
                    raise SetupError(f"Clip {i + 1} can't be read: {error}") from error
                out_of.append(os.path.basename(names[i - own]))      # a broken file in the folder doesn't stop the film
                log.warning("Join Clips: %s is left out: %s", names[i - own], error)
                continue
            turn += loose
            stay.append(i)
        rate = J.rate_near(film_fps[0], films[0].fps) if film_fps[0] else films[0].fps
        try:
            places = J.plan([(c.count, c.fps) for c in films], rate, transition, seconds[0], *([J.numbers(text[0], len(found), *name)[i] for i in stay] for text, *name in ((cut_start,), (cut_end, "cut_end"))))
        except ValueError as error:
            raise SetupError(str(error)) from error
        lossless, first = quality == J.LOSSLESS, films[0].file
        size = size_of(films[0].size, width[0], height[0], True)
        keeps = ("yuv420p", "yuv422p", "yuv444p", "yuv420p10le", "yuv422p10le", "yuv444p10le") if lossless else ("yuv420p",)
        look = first.look if first and first.straight and first.look.format in keeps else J.Look(*size, "yuv444p", 1, 1, 1, 1) if lossless else None    # yuv444p: every pixel keeps its own colour
        rates = [c.rate for c in films if c.rate]
        heard = 0 if not rates else max(rates) if lossless else 44100 if set(rates) == {44100} else 48000
        untouched = transition == J.CUT and size == films[0].size and all(p.first == 0 and p.frames == c.count for p, c in zip(places, films))
        steps = J.alike([c.file for c in films], rate) if untouched else None
        node_id = cls.hidden.unique_id
        say, total = _say(node_id[0] if isinstance(node_id, list) else node_id), places[-1].end
        progress, track, wanted = ProgressBar(total), J.Track(transition, round(sound_fade[0] * heard)), None

        def sound(i):
            """The part of clip i in the film's sound, finished up to its transition into the next."""
            nonlocal wanted
            c, p = films[i], places[i]
            at = lambda frame: J.sample(frame, rate, heard)
            n, own = at(p.end) - at(p.start), c.sound()
            if own is None:
                wave = np.zeros((2, n), np.float32)
            else:
                wave, old = own
                wave = J.exactly(J.resampled(wave[:, J.sample(p.first, p.fps, old):], old, heard), 0, n, heard)
                if same_loudness[0]:
                    level = J.loudness(wave, heard)
                    wanted = level if wanted is None else wanted
                    much = J.gain(level, wanted, wave)
                    wave = wave * np.float32(much) if much != 1 else wave
                wave = np.broadcast_to(wave, (2, n))
            return track.add(wave, at(p.start + p.fade_in) - at(p.start), at(p.end) - at(p.end - p.fade_out))

        folder = folder_paths.get_temp_directory()
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, f"magi2_film_{uuid.uuid4().hex[:12]}.{'mov' if lossless else 'mp4'}")
        out, box = None, None

        def tick(i):
            mm.throw_exception_if_processing_interrupted()
            if i % 25 == 0:
                progress.update_absolute(i, total)

        try:
            if steps:
                box = first.open()
                out = J.Writer(path, rate, heard, quality, template=box.streams.video[0])
                for i, (c, s) in enumerate(zip(films, steps)):
                    if heard:
                        out.sound(sound(i))
                    with c.file.open() as source:
                        some = (p for p in source.demux(source.streams.video[0]) if p.size and not getattr(p, "is_discard", False))
                        for packet, (pts, dts) in zip(some, s):
                            tick(out.shown)
                            out.packet(packet, places[i].start + pts, places[i].start + dts)
            else:
                out = J.Writer(path, rate, heard, quality, look, size)
                begins = {p.start: i for i, p in enumerate(places)}
                for n, frame in enumerate(J.film([c.frames for c in films], places, rate, transition, fitter(size, look, frame_fit[0]))):
                    tick(n)
                    if heard and n in begins:
                        out.sound(sound(begins[n]))
                    out.picture(frame)
            out.close(coded=not steps)
        except BaseException:
            if out is not None:
                try:
                    out.out.close()
                except Exception:                                    # the first error counts
                    pass
            system.remove(path)
            raise
        finally:
            if box is not None:
                box.close()
        progress.update_absolute(total, total)
        say(f"{len(films)} clips, {size[0]} x {size[1]}, {float(total / rate):.2f} s at {float(rate):g} frames per second" + (", pictures not coded again" if steps else "")
            + (f". Left out, because they can't be read: {', '.join(out_of)}" if out_of else ""))
        return io.NodeOutput(InputImpl.VideoFromFile(path))


NODE_CLASS_MAPPINGS = {"MAGI2HomeJoinClips": MAGI2HomeJoinClips}
NODE_DISPLAY_NAME_MAPPINGS = {"MAGI2HomeJoinClips": "MAGI-2 Home Join Clips"}
