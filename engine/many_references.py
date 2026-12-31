"""All references in one node, whose inputs grow: a picture, a video or a sound on each."""
from collections.abc import Mapping                                 # a sound: the one of VideoHelperSuite is no dict
from dataclasses import replace

import torch
from comfy_api.latest import io

from ..nodes import _say
from . import media_files, references as R
from .settings import SetupError, changed
from .take import AS_WRITTEN, CHOICES, lines

MOST = 100                                                           # ComfyUI's own limit
VIDEO, EACH = R.KINDS
CHOOSE, CHOOSERS = "choose", 9                                         # a menu for each of the first nine: one video and eight pictures


def gather(refs, previous=None, video_sound=True, too_long="whole", fps=R.FPS, several_pictures=VIDEO, say=lambda text: None, leave_out=0., take=None):
    """refs: {"ref_1": IMAGE, VIDEO or AUDIO, ...}. Returns the bundle, those of `previous` behind, so that the names on the inputs hold.
    leave_out: for the pictures and videos of this node, see references.encode().
    take: {"ref_1": what the clip takes from it, one of take.CHOICES}."""
    groups, shown, moved, each = [], [], [], False
    for name in sorted((n for n, v in refs.items() if v is not None), key=lambda n: int(n.rsplit("_", 1)[1])):
        thing, first = refs[name], len(groups) + 1
        kind = "audio" if isinstance(thing, Mapping) else "video" if not isinstance(thing, torch.Tensor) or len(thing) > 1 and several_pictures == VIDEO else "image"
        if kind == "video" and isinstance(thing, torch.Tensor):
            say(f"{name}: {len(thing)} pictures, used as a video with {fps:g} frames per second")
        new = R.add(None, **{kind: thing}, fps=fps, own=video_sound, cut=too_long == "cut", say=lambda text: say(f"{name}: {text}")).groups
        new = [replace(g, leave_out=leave_out, take=(take or {}).get(name) or AS_WRITTEN) for g in new]
        groups, each = [*groups, *new], each or len(new) > 1
        shown.append(int(name.rsplit("_", 1)[1]))
        now = f"ref_{first}" + (f" to ref_{len(groups)}" if len(new) > 1 else "")
        if now != name:
            moved.append(f"{now} for the input {name}")
    if each:                                                         # one input holds several, so the names cannot be those of the inputs
        changed(f"References: in the prompt, write {', '.join(moved)}.")
    made = R.Bundle(tuple(groups), () if each or shown == list(range(1, len(shown) + 1)) else tuple(shown))
    if previous is not None:
        n, made = len(groups), R.longer(made, R.bundle(previous).groups)
        if n < len(made.groups) and n:
            say(f"The references of the other node are ref_{made.numbers()[n]}" + (f" to ref_{made.numbers()[-1]}" if len(made.groups) > n + 1 else "") + " in the prompt")
    if not made.groups:
        raise SetupError("Connect a picture, a video or a sound, or bypass this node (Ctrl+B).")
    for line in lines(made):
        say(f"In front of the prompt: {line}")
    return made


class MAGI2HomeReferences(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        wire = io.MultiType.Input("ref", types=[io.Image, io.Video, io.Audio], tooltip="A picture, a video or a sound. In the prompt, use the name of the input, such as ref_1, and say what to keep of it.")
        menu = lambda i: io.Combo.Input(f"ref_{i}", options=list(CHOICES), default=AS_WRITTEN, tooltip=f"What the clip takes from ref_{i}. as written: only what your prompt says.")
        old = io.Custom("MAGI2_REFERENCES,MAGI2_REF_SPEC")
        return io.Schema(
            node_id="MAGI2HomeReferences", display_name="MAGI-2 Home References", category="MAGI-2 Home",
            description="Experimental. What the clip should follow: people, objects, places, styles, movements, voices. One picture, video or sound per slot. A new slot appears when the last one is connected.",
            inputs=[io.Autogrow.Input("refs", template=io.Autogrow.TemplateNames(wire, names=[f"ref_{i}" for i in range(1, MOST + 1)], min=0)),
                    io.Boolean.Input("video_sound", default=True, advanced=True, tooltip="Also take the sound inside the videos."),
                    io.Combo.Input("too_long", options=["whole", "cut"], default="whole", advanced=True, tooltip="The model was made for at most 30 s of a video or sound. whole: a longer one is used whole. cut: only its first 30 s."),
                    io.Combo.Input("several_pictures", options=[VIDEO, EACH], default=VIDEO, advanced=True, tooltip="When one input brings several pictures. one video: they are the frames of one video. one reference each: every picture gets a number of its own (ref_1, ref_2 and so on), so the references after them get higher numbers. The report lists them."),
                    io.Float.Input("fps", default=12.5, min=.01, max=1000., step=.01, advanced=True, tooltip="Frames per second of a video that comes as pictures."),
                    old.Input("references", optional=True, tooltip="More references, from 'MAGI-2 Home Reference' or another node. Their numbers go on after the references of this node."),
                    io.Combo.Input("detail", options=list(R.DETAIL), default=R.DETAIL[0], optional=True, tooltip="For the pictures and videos of this node. all: the model sees everything in them. leave out what looks alike: without smooth areas, black borders and what a video repeats, which makes the steps shorter."),
                    io.Float.Input("leave_out", default=R.LEAVE_OUT, min=0., max=.95, step=.05, optional=True, advanced=True, tooltip="For 'leave out what looks alike': the most that goes, as a share of each picture and video. 0.5: at most half. The larger number counts, here or in 'MAGI-2 Home Encode References'."),
                    io.DynamicCombo.Input("take", options=[io.DynamicCombo.Option(AS_WRITTEN, []), io.DynamicCombo.Option(CHOOSE, [menu(i) for i in range(1, CHOOSERS + 1)])], optional=True,
                                          tooltip="What the clip takes from each reference. as written: only what your prompt says. choose: a menu for each, such as person, place or camera and cuts. The line for it is put in front of every prompt."),
                    io.String.Input("files", default="", multiline=True, optional=True, advanced=True, tooltip="More pictures, videos and sounds by their path, one per line. Their numbers go on after the connected inputs. A name alone is looked for in ComfyUI's folder input. Clips from 'MAGI-2 Home Save Clip' don't contain full paths; other save nodes write them into the clip's workflow.")],
            outputs=[io.Custom("MAGI2_REFERENCES").Output(display_name="references", tooltip="For 'MAGI-2 Home Text Encode' and 'MAGI-2 Home Encode References'.")],
            hidden=[io.Hidden.unique_id])

    @classmethod
    def validate_inputs(cls, files=""):
        try:
            media_files.find(files if isinstance(files, str) else "")       # not a text: another node makes it during the run
        except SetupError as e:
            return str(e)
        return True

    @classmethod
    def fingerprint_inputs(cls, files="", **others):
        return media_files.state(files) if isinstance(files, str) else ""

    @classmethod
    def execute(cls, video_sound, too_long, several_pictures, fps, refs=None, references=None, detail=R.DETAIL[0], leave_out=R.LEAVE_OUT, take=None, files=""):
        say = _say(cls.hidden.unique_id)
        return io.NodeOutput(gather(media_files.add(refs or {}, files, say), references, video_sound, too_long, fps, several_pictures, say, R.share(detail, leave_out), take))


NODE_CLASS_MAPPINGS = {"MAGI2HomeReferences": MAGI2HomeReferences}
NODE_DISPLAY_NAME_MAPPINGS = {"MAGI2HomeReferences": "MAGI-2 Home References"}
