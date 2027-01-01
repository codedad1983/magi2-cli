"""'MAGI-2 Home Mix Sound': music, noises or a voice under a finished clip. What it does with the sound is in engine/mix_sound.py."""
import copy
import os
import uuid

import torch

from .engine import mix_sound as M
from .nodes import _say

NO_VIDEO = "'video' of 'MAGI-2 Home Mix Sound' has only a sound, so no video comes out. Connect a video there, or take the output 'audio' for 'Create Video'."


def uneven(clips, added):
    """What happens with lists of different length, in words"""
    a, b = len(clips), len(added)
    if a == b or (clips if a < b else added)[-1] is None:
        return []
    if min(a, b) == 1:
        return [f"The same added sound for all {a} clips." if b == 1 else f"The same clip for all {b} added sounds."]
    return [f"{a} clips, {b} added sounds: the last {'clip' if a < b else 'sound'} is used again."]


def is_video(x):
    return hasattr(x, "get_components")


class Film:
    """A video whose sound changes. Its pictures stay as they are."""
    def __init__(self, video):
        self.parts = None
        if hasattr(video, "_decode_frames"):                         # from a file
            from .join_node import Clip
            self.clip = Clip(video, None)
            self.samples, own = round(self.clip.count / self.clip.fps * M.RATE), self.clip.sound()
            sound = None if own is None else {"waveform": torch.from_numpy(own[0])[None], "sample_rate": own[1]}
        else:
            self.parts = video.get_components()
            self.samples, sound = round(len(self.parts.images) / self.parts.frame_rate * M.RATE), self.parts.audio
        self.sound = (M.clips(sound) or [None])[0]
        if self.sound is not None:
            from .engine.join import exactly
            self.sound = exactly(self.sound, 0, self.samples, M.RATE)

    def with_sound(self, wave):
        from comfy_api.latest import InputImpl
        if self.parts is not None:
            parts = copy.copy(self.parts)
            parts.audio = {"waveform": M.tensor(wave), "sample_rate": M.RATE}
            return InputImpl.VideoFromComponents(parts)
        import folder_paths
        from comfy import model_management as mm
        from .engine import join as J
        from .join_node import fitter
        c, folder = self.clip, folder_paths.get_temp_directory()
        os.makedirs(folder, exist_ok=True)
        path, box, out = os.path.join(folder, f"magi2_sound_{uuid.uuid4().hex[:12]}.mp4"), None, None
        steps = J.alike([c.file], c.fps)
        try:
            if steps:                                                # the pictures are copied, not coded again
                box = c.file.open()
                out = J.Writer(path, c.fps, M.RATE, J.HIGH, template=box.streams.video[0])
                out.sound(wave)
                for packet, times in zip((p for p in box.demux(box.streams.video[0]) if p.size and not getattr(p, "is_discard", False)), steps[0]):
                    mm.throw_exception_if_processing_interrupted()
                    out.packet(packet, *times)
            else:
                size = tuple(x // 2 * 2 for x in c.size)
                look = c.file.look if c.file.straight and c.file.look.format == "yuv420p" and size == tuple(c.size) else None
                out, fit = J.Writer(path, c.fps, M.RATE, J.HIGH, look, size), fitter(size, look, "crop")
                out.sound(wave)
                for frame in c.frames():
                    mm.throw_exception_if_processing_interrupted()
                    out.picture(fit(frame))
            out.close(coded=not steps)
        except BaseException:
            if out is not None:
                try:
                    out.out.close()
                except Exception:                                    # the first error counts
                    pass
            if os.path.exists(path):
                os.remove(path)
            raise
        finally:
            if box is not None:
                box.close()
        return InputImpl.VideoFromFile(path)


class MAGI2HomeMixSound:
    CATEGORY = "MAGI-2 Home/Edit"
    RETURN_TYPES = ("VIDEO", "AUDIO")
    RETURN_NAMES = ("video", "audio")
    OUTPUT_TOOLTIPS = ("The clip with its new sound, if a video is connected. For 'Save Video'.", "The new sound: stereo, 44.1 kHz, as long as the clip. For 'Create Video' or 'Preview Audio'.")
    FUNCTION = "make"
    INPUT_IS_LIST, OUTPUT_IS_LIST = True, (True, True)
    DESCRIPTION = "Puts music, noises or a voice under a finished clip. Music gets quieter by itself while somebody speaks. Connect video to 'Save Video'."

    @classmethod
    def INPUT_TYPES(cls):
        number = lambda default, low, high, step, tip, **more: ("FLOAT", {"default": default, "min": low, "max": high, "step": step, "round": 0.1, "tooltip": tip, **more})
        return {"required": {
            "video": ("VIDEO,AUDIO", {"tooltip": "The finished clip: from 'Load Video' or 'Create Video'. Or only its sound: 'audio' from 'MAGI-2 Home Decode'."}),
            "add": ("AUDIO", {"tooltip": "The sound to add, for example from 'Load Audio'. Any length, mono or stereo."}),
            "added_is": (list(M.KINDS), {"default": M.MUSIC, "tooltip": "music and noises lie under the clip's voices. voice: the added voice is in front, and the clip gets quieter under it."}),
            "volume_db": number(0.0, -60.0, 60.0, 0.5, "Volume of the added sound. 0: automatic. Higher is louder."),
            "lower_under_voice": number(10.0, 0.0, 60.0, 0.5, "By how many dB the sound under a voice goes down while somebody speaks. 0: not at all."),
        }, "optional": {
            "start": number(0.0, 0.0, 86400.0, 0.1, "Second of the clip at which the added sound begins.", advanced=True),
            "if_shorter": (list(M.SHORTER), {"default": M.REPEAT, "advanced": True, "tooltip": "If music or noises are shorter than the clip. repeat: they go on without a gap. once: they end softly. A voice is never repeated."}),
            "fade_in": number(0.3, 0.0, 60.0, 0.1, "Seconds in which music comes in.", advanced=True),
            "fade_out": number(1.5, 0.0, 60.0, 0.1, "Seconds in which music goes out at the end.", advanced=True),
            "keep_from_clip": (list(M.KEEP), {"default": M.ALL, "advanced": True, "tooltip": "What stays of the clip's own sound. only the speech: its noises fade out in the pauses, and whispering can go with them."}),
            "loudness": number(-14.0, -60.0, 0.0, 0.5, "Loudness of the whole in LUFS. -14: as on YouTube and most websites. 0: the clip keeps its own.", advanced=True),
        }, "hidden": {"node_id": "UNIQUE_ID"}}

    def make(self, video, add, added_is=(M.MUSIC,), volume_db=(0.,), lower_under_voice=(10.,), start=(0.,), if_shorter=(M.REPEAT,), fade_in=(.3,), fade_out=(1.5,), keep_from_clip=(M.ALL,), loudness=(-14.,), node_id=(None,)):
        films = [one for x in video for one in ([x] if is_video(x) else M.clips(x) or [None])]
        added = [one for x in add for one in M.clips(x) or [None]]
        for name, some in ("video", films), ("add", added):
            if not some:
                raise ValueError(f"Nothing arrived at '{name}'. The clips before it were stopped, or there were none.")
        at = lambda some, i: some[min(i, len(some) - 1)]             # as ComfyUI does it: the last one again, if there are fewer
        videos, sounds, lines, count = [], [], [], max(len(films), len(added))
        for i in range(count):
            one, more, film = at(films, i), at(added, i), None
            if is_video(one):
                film = Film(one)
                one = film.sound
            if one is None and more is None:
                raise ValueError("Both sounds are empty. Connect a clip and the sound to add.")
            lufs = at(loudness, i)
            wave, line = M.mix(one, more, at(added_is, i), at(volume_db, i), at(lower_under_voice, i), at(keep_from_clip, i), at(start, i), at(if_shorter, i), at(fade_in, i), at(fade_out, i),
                               lufs if lufs < 0 else None, film and film.samples)
            if film is None:
                from comfy_execution.graph_utils import ExecutionBlocker
                videos.append(ExecutionBlocker(NO_VIDEO))
            else:
                videos.append(film.with_sound(wave))
            sounds.append({"waveform": M.tensor(wave), "sample_rate": M.RATE})
            lines.append(f"Clip {i + 1}: {line}" if count > 1 else line)
        _say(node_id[0])("\n".join(uneven(films, added) + lines))
        return videos, sounds


NODE_CLASS_MAPPINGS = {"MAGI2HomeMixSound": MAGI2HomeMixSound}
NODE_DISPLAY_NAME_MAPPINGS = {"MAGI2HomeMixSound": "MAGI-2 Home Mix Sound"}
