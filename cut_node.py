"""'MAGI-2 Home Cut Clip': the good seconds of a clip, as a loop or at another speed. What it calculates is in engine/cut.py."""
from fractions import Fraction

from .engine import cut as C
from .nodes import _say


class MAGI2HomeCutClip:
    CATEGORY = "MAGI-2 Home/Edit"
    RETURN_TYPES = ("VIDEO", "IMAGE", "AUDIO", "FLOAT")
    RETURN_NAMES = ("video", "images", "audio", "fps")
    OUTPUT_TOOLTIPS = ("For 'Save Video' or any node that takes a video.", "The frames, for 'MAGI-2 Home Save Clip'.", "The sound that belongs to them.", "Frames per second at the chosen speed.")
    FUNCTION = "make"
    DESCRIPTION = "Keeps the good seconds of a clip, makes a loop of them, or changes their speed. Connect 'Save Video'."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "video": ("VIDEO,IMAGE", {"tooltip": "The clip, from 'Load Video' or 'MAGI-2 Home Decode'."}),
            "start": ("FLOAT", {"display_name": "from", "default": 0.0, "min": 0.0, "max": 36000.0, "step": 0.1, "round": 0.001, "tooltip": "The second at which it begins."}),
            "end": ("FLOAT", {"display_name": "to (0: end)", "default": 0.0, "min": 0.0, "max": 36000.0, "step": 0.1, "round": 0.001, "tooltip": "The second at which it ends. 0: the end of the clip."}),
            "loop": (list(C.LOOPS), {"default": C.OFF, "tooltip": "For a clip that repeats. cut: start and end move to two moments that look alike. blend: the end also passes into the start."}),
            "speed": ("FLOAT", {"default": 1.0, "min": 0.05, "max": 20.0, "step": 0.05, "round": 0.001, "tooltip": "0.5: slow motion, half as fast. 2: twice as fast. All frames stay; the frame rate changes."}),
            "loop_search": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 60.0, "step": 0.1, "round": 0.001, "advanced": True, "tooltip": "For loop: how many seconds start and end may move. Higher: a better match, perhaps a shorter clip."}),
            "blend_seconds": ("FLOAT", {"default": 0.4, "min": 0.0, "max": 10.0, "step": 0.05, "round": 0.001, "advanced": True, "tooltip": "For blend: how long the end passes into the start. It uses the pictures before the start, so the clip may begin that much later."}),
            "keep_pitch": ("BOOLEAN", {"default": True, "advanced": True, "tooltip": "For speed: voices and music keep their pitch. Off: like a tape, slower is lower."}),
        }, "optional": {
            "audio": ("AUDIO", {"tooltip": "The sound of a clip that comes as frames. Beside a video, it replaces the video's own."}),
            "fps": ("FLOAT", {"default": 12.5, "min": 0.1, "max": 1000.0, "step": 0.01, "advanced": True, "tooltip": "Only for a clip that comes as frames. Connect 'fps' of 'MAGI-2 Home Decode'."}),
        }, "hidden": {"node_id": "UNIQUE_ID"}}

    def make(self, video, start, end, loop=C.OFF, speed=1., loop_search=1., blend_seconds=.4, keep_pitch=True, audio=None, fps=12.5, node_id=None):
        import numpy as np
        import torch
        from comfy_api.latest import InputImpl, Types
        from .engine.continued import pieces, steady
        from .engine.join import rate_near
        from .engine.settings import SetupError
        video = steady(video)
        if not isinstance(video, torch.Tensor):
            fps = video.get_frame_rate() if hasattr(video, "get_frame_rate") else video.get_components().frame_rate
        rate = rate_near(float(fps), None)                           # 23.976 is 24000/1001
        heard, kept, looks, count, each = [], [], [], 0, float(rate)
        wish = round(blend_seconds * each) if loop == C.BLEND else 0
        low, high = round(start * each) - wish, max(round(end * each), round(start * each) + 1) if end > 0 else float("inf")
        for x in pieces(video, heard if audio is None else None):
            if loop != C.OFF:
                looks.append(C.small(x.float().cpu().numpy()))
            a, b = max(0, low - count), min(len(x), high - count)
            if b > a:                                                # only these frames stay in the RAM
                kept.append((count + a, x[a:b]))
            count += len(x)
        if not count:
            raise SetupError("The clip has no pictures. Choose another file, or check what is connected to video.")
        try:
            first, stop = C.chosen(count, each, start, end)
        except ValueError as error:
            raise SetupError(str(error)) from error
        blend, words = 0, ""
        if loop != C.OFF:
            wish = min(wish, (stop - first) // 4)
            first, stop, jump = C.loop_point(np.concatenate(looks), first, stop, round(loop_search * each), wish)
            blend = min(wish, first)
            words = f", loop from {first / each:.2f} to {stop / each:.2f} s"
            if jump > 1.5 and not blend:
                words += ". The start doesn't look like the end: raise loop_search, or choose blend"
        begin, frames = kept[0][0], torch.cat([x for _, x in kept])
        images = frames[first - begin:stop - begin]
        if blend:
            w = torch.from_numpy(C.weights(blend)).to(images)[:, None, None, None]
            images = torch.cat([images[:-blend], images[-blend:] * (1 - w) + frames[first - blend - begin:first - begin] * w])
        elif len(images) < len(frames):
            images = images.clone()                                  # so the frames left out give their RAM back
        if audio is not None:
            heard = [audio["waveform"][0], audio["sample_rate"]]
        sound = None
        if heard and heard[0].numel():
            wave = C.sound(heard[0].detach().float().cpu().numpy(), int(heard[1]), each, first, stop, count, speed, keep_pitch, loop, blend)
            sound = {"waveform": torch.from_numpy(np.ascontiguousarray(wave))[None], "sample_rate": int(heard[1])}
        shown = (rate * Fraction(speed).limit_denominator(1000)).limit_denominator(100000)
        _say(node_id)(f"{len(images)} frames, {len(images) / float(shown):.2f} s at {float(shown):g} frames per second{words}")
        made = InputImpl.VideoFromComponents(Types.VideoComponents(images=images, audio=sound, frame_rate=shown))
        return made, images, sound, float(shown)


NODE_CLASS_MAPPINGS = {"MAGI2HomeCutClip": MAGI2HomeCutClip}
NODE_DISPLAY_NAME_MAPPINGS = {"MAGI2HomeCutClip": "MAGI-2 Home Cut Clip"}
