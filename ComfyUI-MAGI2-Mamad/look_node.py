"""'MAGI-2 Home Match Look': a clip gets the colors and the grain of another one, so that both fit into one film."""
from fractions import Fraction

import torch
from comfy_api.latest import InputImpl, Types, io

from .engine import look as L
from .engine.continued import steady
from .nodes import _say

AT_ONCE = 4                                                          # frames


def through(frames, table):
    """[n, H, W, 3] through the table [r, g, b, 3]"""
    at = (frames.clamp(0, 1) * 2 - 1).flip(-1)[None]                 # torch counts the last axis first
    return torch.nn.functional.grid_sample(table.permute(3, 0, 1, 2)[None], at, mode="bilinear", padding_mode="border", align_corners=True)[0].movedim(0, -1)


def grained(frames, first, amount, seed):
    """The same grain on every run, and another one on every frame"""
    out = []
    for i, frame in enumerate(frames, first):
        noise = torch.randn(*frame.shape[:2], 1, generator=torch.Generator().manual_seed((seed + i) % 2 ** 63))
        out.append(frame + amount * noise)
    return torch.stack(out).clamp_(0, 1)


def read(clip):
    """(pictures, fps or None, sound or None)"""
    if isinstance(clip, torch.Tensor):
        return clip, None, None
    parts = steady(clip).get_components()
    return parts.images, parts.frame_rate, parts.audio


def seen(images):
    return L.measured(images[i, ..., :3].float().cpu().numpy() for i in L.chosen(len(images)))


class MAGI2HomeMatchLook(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        wire = lambda name, tooltip: io.MultiType.Input(name, types=[io.Video, io.Image], tooltip=tooltip)
        return io.Schema(
            node_id="MAGI2HomeMatchLook", display_name="MAGI-2 Home Match Look", category="MAGI-2 Home/Edit", is_experimental=True,
            description="Gives a clip the colors and the grain of another one, for example before 'MAGI-2 Home Join Clips'. Experimental.",
            inputs=[wire("clip", "The clip to change."),
                    wire("like", "The clip, or a picture, whose look it gets."),
                    io.Float.Input("colors", default=1.0, min=0.0, max=1.0, step=0.05, tooltip="How far its colors and its light move towards the other clip. 0: not at all."),
                    io.Float.Input("grain", default=1.0, min=0.0, max=2.0, step=0.05, tooltip="1: as much grain as the other clip. 0: none is added. Grain that is there is never taken away."),
                    io.Float.Input("contrast", default=1.0, min=0.0, max=1.0, step=0.05, advanced=True, tooltip="How far light and dark, and the colors, spread as in the other clip. Lower it if the two clips show very different places. 0: only the average color and light move."),
                    io.Int.Input("grain_seed", default=0, min=0, max=0xffffffff, advanced=True, tooltip="Another number gives other grain."),
                    io.Float.Input("fps", default=12.5, min=0.1, max=1000.0, step=0.01, advanced=True, tooltip="Only for clips that come as pictures. Connect 'fps' of 'MAGI-2 Home Decode'.")],
            outputs=[io.Video.Output(display_name="video", tooltip="With the clip's own sound. For 'MAGI-2 Home Join Clips' or 'Save Video'."), io.Image.Output(display_name="images")],
            hidden=[io.Hidden.unique_id])

    @classmethod
    def execute(cls, clip, like, colors, grain, contrast, grain_seed, fps):
        from comfy import model_management as mm
        from comfy.utils import ProgressBar
        images, rate, sound = read(clip)
        mine, theirs = seen(images), seen(read(like)[0])
        table, more = torch.from_numpy(L.table(mine, theirs, colors, contrast)).float(), L.missing_grain(mine, theirs, grain)
        out, bar = torch.empty(*images.shape[:3], 3), ProgressBar(len(images))
        for a in range(0, len(images), AT_ONCE):
            mm.throw_exception_if_processing_interrupted()
            part = images[a:a + AT_ONCE, ..., :3].float().cpu()
            part = through(part, table) if colors else part.clamp(0, 1)
            out[a:a + AT_ONCE] = grained(part, a, more, grain_seed) if more > 5e-4 else part
            bar.update_absolute(min(a + AT_ONCE, len(images)))
        light = lambda look: f"{100 * look[0][0]:.0f}"
        _say(cls.hidden.unique_id)(f"Light {light(mine)} -> {light(theirs)} of 100, colors {colors:g}. Grain added: {255 * more:.1f} of 255.")
        video = InputImpl.VideoFromComponents(Types.VideoComponents(images=out, audio=sound, frame_rate=Fraction(fps).limit_denominator(1001) if rate is None else rate))
        return io.NodeOutput(video, out)


NODE_CLASS_MAPPINGS = {"MAGI2HomeMatchLook": MAGI2HomeMatchLook}
NODE_DISPLAY_NAME_MAPPINGS = {"MAGI2HomeMatchLook": "MAGI-2 Home Match Look"}
