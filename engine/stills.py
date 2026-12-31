"""Stills first, for 'MAGI-2 Home Scenes': one picture for every scene, all in one Run, before the film is made. Each scene then begins with its picture.
They lie in output/magi2_scenes/NAME/stills with a number of their own, which grows through the whole film. Nothing is ever replaced.
Which still belongs to a scene follows from its text and size, as with the takes: the newest one that fits. A line 'still: 3' above the text takes this one, 'still: mine.png' a picture from ComfyUI's input folder,
'still: no' none, then the scene goes on where the one before ends."""
import hashlib
import json
import os
import re
import uuid
from dataclasses import replace

from .long_times import Timed
from .settings import SetupError

MISSING = "?"                                                        # the picture of a scene that has none yet: no take fits it
ENDS = "png", "jpg", "jpeg", "webp", "bmp"
OWN_LINE = re.compile(rf"\s*still\s*[:=]\s*\"?(\S.*\.(?:{'|'.join(ENDS)}))\"?\s*$", re.I)       # a name may have spaces if it stands alone in its line
MORE = 4                                                             # stills that 'still again' makes for one scene: reading the experts takes nearly all of the time, however many there are
WORDS = "One still picture: how this scene begins."                  # stands before the text of the scene


class Prompts(str):
    """The text for 'Text Encode': several prompts in one wire. Any other node sees them as one text."""
    def __new__(cls, prompts):
        self = super().__new__(cls, "\n\n".join(prompts))
        self.several = list(prompts)
        return self


def value(text, yes, no):
    """What stands behind 'still:' -> None (make one), False (none), the number of a still, the name of a picture, or "wrong" if this is a sentence"""
    low = text.lower()
    if low.isdigit():
        return int(low) or False
    return None if low in yes else False if low in no else text if low.rpartition(".")[2] in ENDS and "." in low else "wrong"


# ---- pictures

_known = {}                                                          # (path, time, size) -> what tells this picture from another


def own(name):
    """The path of a picture in ComfyUI's input folder, or None. Never one outside of it."""
    import folder_paths
    base = os.path.realpath(folder_paths.get_input_directory())
    path = os.path.realpath(os.path.join(base, name.replace("\\", "/")))
    return path if path.startswith(base + os.sep) and os.path.isfile(path) else None


def mark(path):
    about = os.stat(path)
    key = path, about.st_mtime_ns, about.st_size
    if key not in _known:
        with open(path, "rb") as f:
            _known[key] = "file " + hashlib.sha256(f.read()).hexdigest()[:16]
    return _known[key]


def read(path):
    """[1, h, w, 3], 0 to 1"""
    import numpy as np
    import torch
    from PIL import Image, ImageOps
    with Image.open(path) as picture:
        return torch.from_numpy(np.asarray(ImageOps.exif_transpose(picture).convert("RGB")).astype("float32") / 255)[None]


# ---- which one belongs to which scene

def same(a, b):
    return " ".join(a.split()) == " ".join(b.split())


def fitting(stills, text, width, height):
    """The stills made for this text that are large enough and have the same shape, the oldest first."""
    return [s for s in stills if s["width"] >= width and abs(s["width"] / s["height"] / (width / height) - 1) < .02 and same(s["text"], text)]


def given(scenes, project, always, width, height, wanted, first, tell):
    """[Scene] -> the same with the picture that each begins with. wanted: 'stills first' is on. first: scene 1 has a picture from first_frame.
    text: with every_scene, as it is made."""
    from .scenes import together_as

    def one(scene):
        still = scene.still
        if still is False:
            return scene
        if isinstance(still, str):
            path = own(still)
            if path is None:
                raise SetupError(f"{scene.name}: the picture {still} is not in ComfyUI's input folder. Choose another one.")
            return replace(scene, picture=mark(path), cut=True)
        if still is not None:
            found = next((s for s in project.stills if s["number"] == still), None)
            if found:
                return replace(scene, picture=found["id"], cut=True)
            tell(f"{scene.name}: there is no still {still}." + (" The newest one is used." if wanted else ""))
        if not wanted or scene.first == 1 and first:
            return scene
        fits = fitting(project.stills, together_as([scene], always), width, height)
        return replace(scene, picture=fits[-1]["id"] if fits else MISSING, cut=True)
    return [one(s) for s in scenes]


def path_of(project, scene):
    """The file of the picture that this scene begins with, or None if it has none of its own."""
    if not scene.picture or scene.picture == MISSING:
        return None
    if isinstance(scene.still, str):
        return own(scene.still)
    return next((project.still(s) for s in project.stills if s["id"] == scene.picture), None)


def to_make(scenes, again, scene, first, tell):
    """The scenes that get a still in this Run: those without one, or with 'still again' the chosen one, 0: all."""
    if not again:
        return [s for s in scenes if s.picture == MISSING]
    if not scene:
        some = [s for s in scenes if s.still is None and not (s.first == 1 and first)]
        if not some:
            tell("Every scene has a picture of its own, so the new stills are not used yet")
        return some or scenes
    if scene > scenes[-1].last:
        tell(f"scene: {scenes[-1].last} instead of {scene}, because there {'is only 1 scene' if scenes[-1].last == 1 else f'are only {scenes[-1].last} scenes'}.")
    one = next(s for s in scenes if s.last >= min(scene, scenes[-1].last))
    if one.still is not None:
        tell(f"{one.name} keeps its picture, because 'still' stands above its text. Remove that line to use the new one")
    return [one]


def each(todo, count, again, scene):
    """[Scene] -> one entry for every still of this Run, those of a scene side by side"""
    count = max(MORE, count) if again and scene else count
    return [s for s in todo for _ in range(max(1, int(count)))]


def first_seed(todo, always, stills, start, step=1000):
    """The scenes of one Run get this seed and the next ones. Each is new for its text."""
    from .scenes import together_as
    had = [{s["seed"] for s in stills if same(s["text"], together_as([x], always))} for x in todo]
    begin = start + todo[0].first - 1
    return next(s for s in ((begin + step * i) % 2 ** 64 for i in range(sum(map(len, had)) + 1)) if not any(s + k in seeds for k, seeds in enumerate(had)))


def job(project, todo, always, words, seed, width, height, again):
    from .scenes import together_as
    texts = [together_as([s], always) for s in todo]
    return Prompts([Timed(f"{words.strip()}\n\n{t}" if words.strip() else t, 0) for t in texts]), dict(project=project.name, stills=[dict(scene=s.first, text=t) for s, t in zip(todo, texts)], run=uuid.uuid4().hex[:12], seed=seed, width=width, height=height, again=again)


# ---- what 'Save Scene' does with them

def save(project, job, images, metadata, say):
    """Called once for each picture, in turn. images: [n, h, w, 3], usually one. Returns the output for ComfyUI: with the last picture, all of them side by side."""
    from comfy_execution.graph import ExecutionBlocker
    from PIL import Image
    from PIL.PngImagePlugin import PngInfo
    from .scenes import bytes_of
    folder = os.path.join(project.folder, "stills")
    os.makedirs(folder, exist_ok=True)
    for image in images:
        at = sum(s["run"] == job["run"] for s in project.stills)
        if at >= len(job["stills"]):
            break
        number = 1 + max((s["number"] for s in project.stills), default=0)
        while os.path.exists(os.path.join(folder, f"still_{number:03}.png")):
            number += 1
        info = PngInfo()
        for key, text in metadata.items():
            info.add_text(key, text if isinstance(text, str) else json.dumps(text))
        one = dict(id=uuid.uuid4().hex[:12], number=number, file=f"still_{number:03}.png", run=job["run"], seed=job["seed"] + at, width=image.shape[1], height=image.shape[0], **job["stills"][at])
        Image.fromarray(bytes_of(image)).save(project.still(one), pnginfo=info, compress_level=4)
        project.stills.append(one)
        project.write()
    made = [s for s in project.stills if s["run"] == job["run"]]
    ui = {"images": [], "scene_again": []}                           # ComfyUI joins the answers of all calls and wants the same names in each
    if len(made) >= len(job["stills"]):
        names = ", ".join(f"scene {n}: still{'s' if len(own) > 1 else ''} {' and '.join(filter(None, (', '.join(own[:-1]), own[-1])))}" for n in dict.fromkeys(s["scene"] for s in made) if (own := [str(s["number"]) for s in made if s["scene"] == n]))
        say(f"{names}. Press Run for the clips, or set 'run' to 'still again' for others. {project.sub}/stills")
        ui = {"images": [sheet(project, made)], "scene_again": [] if job["again"] is None else [job["again"]]}
    return {"ui": ui, "result": (ExecutionBlocker(None),)}


def sheet(project, made):
    """The stills of this Run side by side with their numbers, as a picture in ComfyUI's temp folder."""
    import folder_paths
    import numpy as np
    from PIL import Image
    from .inputs import scaled
    from .scenes import bytes_of
    from .. import compare_node as C
    names = [f"Scene {s['scene']} · still {s['number']}" for s in made]
    size = made[-1]["width"], made[-1]["height"]
    board = C.Board(C.AUTO, names, size, size, 1., 0)
    if board.width > 1920:
        board = C.Board(C.AUTO, names, size, size, 1., 1920)
    pictures = [bytes_of(scaled(read(project.still(s)).movedim(-1, 1), board.w, board.h, "pad").movedim(1, -1)[0]) for s in made]
    folder, name = folder_paths.get_temp_directory(), f"magi2_stills_{uuid.uuid4().hex[:12]}.png"
    os.makedirs(folder, exist_ok=True)
    Image.fromarray(np.ascontiguousarray(board.draw(pictures, 0, 1, 1))).save(os.path.join(folder, name), compress_level=1)
    return {"filename": name, "subfolder": "", "type": "temp"}


# ---- for the page

def shown(project, scene, always, width, height, wanted, making):
    """{"chosen": number or name, "all": [{number, filename, subfolder, type}], "state"} of one scene for the page. None: it has no picture and gets none."""
    from .scenes import together_as
    if not scene.picture and scene.first not in making:
        return None
    file = lambda s: dict(number=s["number"], filename=s["file"], subfolder=f"{project.sub}/stills", type="output")
    all_, chosen = [file(s) for s in fitting(project.stills, together_as([scene], always), width, height)], None
    if isinstance(scene.still, str):
        folder, _, name = scene.still.replace("\\", "/").rpartition("/")
        all_, chosen = [*all_, dict(number=0, filename=name, subfolder=folder, type="input")], 0
    elif scene.picture and scene.picture != MISSING:
        one = next(s for s in project.stills if s["id"] == scene.picture)
        chosen = one["number"]
        if all(x["number"] != chosen for x in all_):                 # made for another text, and chosen by its number
            all_.append(file(one))
    return dict(chosen=chosen, all=all_, state="running" if scene.first in making else "missing" if scene.picture == MISSING else "")
