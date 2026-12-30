"""The four nodes: Load Model, Text Encode, Sampler, Decode. Loading this file opens no model and does not touch the card."""
import logging
import os
import re
import threading
import time
from functools import partial
from pathlib import Path

from .engine.alisson import SOUND_FILES, TEXT_TYPES, Samples, Text, carried, clips, frame_size, is_theirs, own_encoder, references_wire

log = logging.getLogger("MAGI-2 Home")
HERE = Path(__file__).parent
MODEL, TRUNK, QWEN = "magi2_1-2-4bit.safetensors", "magi2_trunk_int8.safetensors", "qwen3.5_27b_w4a8_int.safetensors"          # shown when nothing is installed yet
AUTO = "auto"
SIZES = {MODEL: " (318 GB)", QWEN: " (18.3 GB)"}                                     # as in the README
TEXTS = "magi2_texts"                                                # in a CONDITIONING: the prompts of several clips
STILL = 2                                                                     # frames at the end of every clip that nearly stand still
DOWNLOAD, THEIRS = "https://huggingface.co/Mamad8/MAGI-2-experts-1-2-4-bit", "https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI"


def _roots():
    """ComfyUI/models/magi2 and every 'magi2' folder of extra_model_paths.yaml."""
    import folder_paths
    try:
        extra = folder_paths.get_folder_paths("magi2")
    except KeyError:
        extra = ()
    return list(dict.fromkeys([*(Path(p) for p in extra), Path(folder_paths.models_dir) / "magi2"]))


# ---- finding the files. ComfyUI asks for the lists at its start, at every refresh and several times before a run, and a folder may lie on a slow or dead network drive

WAIT, FRESH = 2., 1.                                                 # seconds that a folder gets for its answer, and for which the answer counts as new
EXPERTS, PART = re.compile(r"1-2-4bit|experts_1bit|magi2.*(qtip|w4a8)"), re.compile(r"-\d+-of-\d+\.safetensors$")
FOLDER, INDEX = re.compile("magi|qtip|w4a8|expert|trunk"), "model.safetensors.index.json"         # names of subfolders that we open ourselves; ComfyUI's list covers the others
_lock, _known, _asked, _warned = threading.Lock(), {}, {}, set()     # what -> (when, last answer), what -> (thread, since) as long as it has not answered
_listings, _there, _models, _faults, _fitting = {}, set(), {}, {}, [None, None]


def _ask(questions):
    """The answers to {what: question}, all asked at the same time. Each has a thread of its own, because a dead network drive can hold it for minutes. One that takes
    longer than WAIT or fails leaves its last answer, None if there is none. Its late answer counts as soon as it comes; until then nobody waits for it again."""
    def warn(what, why):
        if what not in _warned:
            _warned.add(what)
            log.warning("%s %s. Until it answers, its last known files count. If one is missing, refresh the page later.", what, why)

    def work(what, question):
        answer = _known.get(what, (0, None))[1]
        try:
            answer = question()
        except Exception as e:
            warn(what, f"cannot be read ({e})")
        with _lock:
            _known[what] = time.monotonic(), answer
            del _asked[what]

    with _lock:
        for what, question in questions.items():
            if what not in _asked and (what not in _known or time.monotonic() - _known[what][0] >= FRESH):
                thread = threading.Thread(target=work, args=(what, question), daemon=True)            # daemon: ComfyUI can close without the answer
                _asked[what] = thread, time.monotonic()
                thread.start()
        waiting = {what: _asked[what] for what in questions if what in _asked}
    for what, (thread, since) in waiting.items():
        thread.join(max(0, since + WAIT - time.monotonic()))
        if thread.is_alive():
            warn(what, f"has not answered within {WAIT:g} s")
    return [_known.get(what, (0, None))[1] for what in questions]


def _listing(folder):
    """What a folder holds: name -> "" for a file, "folder", or "link" to a folder. Read again only if its date has changed. A date of the last seconds is not
    trusted: another file could still get the same one."""
    date = os.stat(folder).st_mtime_ns
    old = _listings.get(folder)
    if old and old[0] == date:
        return old[1]
    names, whole = {}, True
    with os.scandir(folder) as entries:
        for e in entries:
            try:
                if e.is_dir():
                    names[e.name] = "link" if e.is_symlink() else "folder"
                elif e.is_file():
                    names[e.name] = ""
                else:
                    whole = False
            except OSError:
                whole = False
    if whole and time.time_ns() - date > 3e9:                         # not with a link that leads nowhere: its target can come back without a new date here
        _listings[folder] = date, names
    return names


def _top(folder):
    """_listing() of a folder for models. One that does not exist or was deleted is empty. If its drive has gone, this raises."""
    try:
        names = _listing(folder)
    except FileNotFoundError:
        if folder in _there and not os.path.isdir(os.path.dirname(folder)):
            raise
        return {}
    _there.add(folder)
    return names


def _inside(folder):
    """_listing() of a subfolder. One that cannot be read must not hide the others."""
    try:
        return _listing(folder)
    except OSError:
        return _listings.get(folder, (0, {}))[1]


def _kinds(name):
    """For which list a file fits by its name: "experts", "trunk", both or none."""
    name = name.lower()
    if not name.endswith(".safetensors"):
        return []
    return [kind for kind, fits in (("experts", EXPERTS.search(name) and not PART.search(name)), ("trunk", "trunk" in name)) if fits]


def _holds_model(folder):
    """True for a folder with the experts as our converter writes them, or with one of the models of MAGI-2-ComfyUI in parts."""
    names = _inside(folder)
    if "planes.bin" in names and "index.json" in names:
        return True
    if INDEX not in names:
        return False
    if folder not in _models or _models[folder][0] is not names:     # the same object as long as the folder's date stays
        from .engine.one_size import is_one
        _models[folder] = names, is_one(folder)
    return _models[folder][1]


def _look(root, every):
    """{"experts": {name: path}, "trunk": ...} in one folder and its subfolders. every: open all of them, otherwise only those with a fitting name."""
    result = {"experts": {}, "trunk": {}}

    def look(names, below):
        for name, folder in sorted(names.items()):
            path = os.path.join(root, below, name)
            if not folder:
                for kind in _kinds(name):
                    result[kind][f"{below}/{name}" if below and every else os.path.join(below, name)] = path
            elif not name.startswith(".") and name != "loras" and (every or below or FOLDER.search(name.lower())):
                if _holds_model(path):
                    result["experts"][f"{below}/{name}" if below else name] = path
                if not below:
                    look(_inside(path), name)
    look(_top(root), "")
    return result


def _from_comfyui():
    """The same from ComfyUI's own list of models/diffusion_models, which goes through all levels and is remembered there. Only names are compared."""
    import folder_paths
    names = folder_paths.get_filename_list("diffusion_models")
    if names != _fitting[0]:
        fits, folders = {"experts": [], "trunk": []}, {}
        for name in names:
            *above, file = name.replace("\\", "/").split("/")
            for kind in _kinds(file):
                fits[kind].append(name)
            if above and (file == "planes.bin" or PART.search(file) or file.startswith("model") and file.endswith(".safetensors")) and not any(a.startswith(".") for a in above):
                folders["/".join(above)] = None
        _fitting[:] = names, (fits, list(folders))
    fits, folders = _fitting[1]
    result = {kind: {name: path for name in some for path in [folder_paths.get_full_path("diffusion_models", name)] if path} for kind, some in fits.items()}
    for folder in folders:
        path = next((path for root in folder_paths.get_folder_paths("diffusion_models") for path in [os.path.join(root, *folder.split("/"))] if _holds_model(path)), None)
        if path:
            result["experts"][folder] = path
    return {**result, "names": names}


def _questions():
    """For _ask(): ComfyUI's list, models/magi2 and models/diffusion_models. The folders are asked themselves too, so that one dead drive does not hide the others."""
    import folder_paths
    folders = {**{str(Path(p)): False for p in folder_paths.get_folder_paths("diffusion_models")}, **{str(p): True for p in _roots()}}
    return {"ComfyUI's list of diffusion_models": _from_comfyui, **{folder: partial(_look, folder, every) for folder, every in sorted(folders.items(), key=lambda f: not f[1])}}


def _plain(name):
    return name.replace("\\", "/")


def _found(kind):
    """Name -> path of the installed files, kind "experts" or "trunk": first those in models/diffusion_models, with their subfolders, then
    those in models/magi2. Files with the whole model come before the experts alone, whose 1-bit file stands for all three. Links work."""
    result = {}
    for answer in _ask(_questions()):
        for name, path in (answer or {}).get(kind, {}).items():
            result.setdefault(_plain(name), (name, Path(path)))      # on Windows, ComfyUI writes folder\file
    return dict(sorted(result.values(), key=lambda item: "1-2-4bit" not in item[0].lower()))


def _names(kind):
    return ([AUTO, *_found(kind)],)


def _theirs(path):
    """True for a model of Alisson's: a file by its name, a folder if it has no planes.bin of ours."""
    name = path.name.lower()
    return bool(re.search("qtip|w4a8", name)) if name.endswith(".safetensors") else not (path / "planes.bin").is_file()


def _fault(name, path):
    """Why this model cannot run, or "". It is checked as before a clip, so an unfinished download is noticed too. Remembered until one of its files changes."""
    from .engine.pieces import partners, read_index
    try:
        if not _theirs(path) and "1-2-4bit" not in path.name.lower() and not _found("trunk"):
            raise FileNotFoundError(f"{TRUNK} is missing")
        files = sorted(e.path for e in os.scandir(path)) if path.is_dir() else [p for p in partners(path) if os.path.isfile(p)]
        stamp = [(p, os.path.getsize(p), os.stat(p).st_mtime_ns) for p in files]
        if _faults.get(path, (None,))[0] != stamp:
            try:
                read_index(_sources(name, path))
                _faults[path] = stamp, ""
            except ValueError as e:                                  # the file itself is wrong. Anything else can be over at the next try
                _faults[path] = stamp, str(e)
        why = _faults[path][1]
    except Exception as e:
        why = str(e) or repr(e)
    if why:
        log.info("auto leaves out %s: %s", name, why)
    return why


def _best(found):
    """(the name that auto takes, the names that it left out because they cannot run). Ours first, then the smallest of Alisson's: all of it is read in every step."""
    def size(name):
        path = found[name]
        try:
            return sum(e.stat().st_size for e in os.scandir(path)) if path.is_dir() else path.stat().st_size
        except OSError:
            return float("inf")

    if len(found) < 2:
        return next(iter(found), None), []
    left = []
    for theirs in (False, True):
        some = [name for name in found if _theirs(found[name]) == theirs]
        for name in sorted(some, key=size) if theirs else some:
            if not _fault(name, found[name]):
                return name, left
            left.append(name)
    return left[0], []                                               # all are unfinished: the first one says what is wrong with it


def _files(experts, trunk):
    """(paths of the three experts files, path of the trunk). In the file with the whole model, all four are the same."""
    paths = _path("experts", experts)
    if trunk != AUTO:
        return paths, _path("trunk", trunk)
    if isinstance(paths, list) and paths[0] == paths[1]:
        return paths, paths[0]
    found = _found("trunk")
    return paths, _path("trunk", TRUNK if TRUNK in found or not found else next(iter(found)))


def _path(kind, name):
    """Only what _found() lists: a name from a workflow file is never used as a path. For the experts, the paths of the three
    files, or three times the file with the whole model."""
    import folder_paths
    found = _found(kind)
    if kind == "experts" and name == AUTO:
        name = _best(found)[0] or MODEL
    if name not in found:                                            # a workflow from Windows on Linux, or the other way round
        name = next((other for other in found if _plain(other) == _plain(name)), name)
    if name not in found:
        folders = folder_paths.get_folder_paths("diffusion_models")      # the first may be the older name, models/unet
        where = next((p for p in folders if Path(p).name == "diffusion_models"), folders[0])
        others = ", with the two 2-bit files," if "experts_1bit" in name.lower() else ""
        late = "".join(f" {what} has not answered yet: if the file is there, try again in a moment." for what in _questions() if what in _asked)
        if found:
            source = THEIRS if re.search("qtip|w4a8", name.lower()) else DOWNLOAD
            raise FileNotFoundError(f"{name} was not found. Choose auto, or an installed file: {', '.join(found)}. Or download {name} from {source}{others} and put it in {where}, then refresh the page.{late}")
        raise FileNotFoundError(f"{name} was not found: download it{SIZES.get(name, '')} from {DOWNLOAD}{others} and put it in {where}, then refresh the page.{late}")
    return _sources(name, found[name]) if kind == "experts" else found[name]


def _sources(name, path):
    """What the engine opens for the experts: a folder with planes.bin, the three files, or three times the file or folder with the whole model."""
    import folder_paths
    from .engine.files import SafeFile
    from .engine.one_size import is_one
    from .engine.pieces import is_whole, partners
    if path.is_dir():
        return [str(path)] * 3 if is_one(path) else path
    try:
        if is_one(path) or is_whole(SafeFile(path)):
            return [str(path)] * 3
    except Exception as e:                                           # also a file of a few bytes
        raise RuntimeError(f"{path} cannot be read as a safetensors file: {e}. Download it again.") from None
    result = [str(path)]
    for other in partners(path)[1:]:                                 # beside the first, or in any other folder that ComfyUI knows
        others = [n for n in (_ask(_questions())[0] or {}).get("names", ()) if Path(n).name == Path(other).name]
        result.append(other if Path(other).is_file() else folder_paths.get_full_path("diffusion_models", others[0]) if others else None)
    if result[1] is None:
        raise FileNotFoundError(f"{Path(partners(path)[1]).name} was not found: download it from {DOWNLOAD} and put it beside {name}.")
    return result


def _part(name, what):
    """A file of models/magi2 with a fixed name."""
    import folder_paths
    for root in [*_roots(), *map(Path, folder_paths.get_folder_paths("vae"))]:
        for file in SOUND_FILES if name == SOUND_FILES[0] else (name,):
            if (root / file).is_file():
                return root / file
    raise FileNotFoundError(f"{name} was not found: it {what}. Download https://huggingface.co/earlab/EAR_VAE/resolve/main/pretrained_weight/ear_vae_44k.pyt (0.6 GB) and save it as {_roots()[-1] / name}.")


WAN = "https://huggingface.co/Comfy-Org/Wan-2.2/resolve/main/split_files/vae/wan2.2_vae.safetensors"


def _after(graph, node):
    """The nodes that get something from this one, directly or through others."""
    ways, seen = [str(node)], set()
    while ways:
        at = ways.pop()
        for other, it in graph.items():
            if other not in seen and any(isinstance(v, (list, tuple)) and len(v) == 2 and str(v[0]) == at for v in it.get("inputs", {}).values()):
                seen.add(other)
                ways.append(other)
    return seen


def look_ahead(graph, node):
    """Before a clip is computed: do the wires fit, and can our Decode behind this node work? ComfyUI drops an output whose file is missing, but still computes
    the clip for the others, such as the report. graph: the workflow, as ComfyUI's hidden PROMPT."""
    references_wire(graph, node)
    behind = [graph[at] for at in _after(graph or {}, node) if graph[at].get("class_type") == "MAGI2HomeDecode"]
    if not behind:
        return
    _part("ear_vae.pyt", "makes the sound")
    for link in (it["inputs"].get("vae") for it in behind):
        loader = graph.get(str(link[0]), {}) if isinstance(link, (list, tuple)) and len(link) == 2 else {}
        name = loader.get("inputs", {}).get("vae_name")
        if loader.get("class_type") != "VAELoader" or not isinstance(name, str):
            continue
        import folder_paths
        import nodes
        try:
            known = name in nodes.VAELoader.vae_list(nodes.VAELoader)
        except Exception:                                            # another ComfyUI: it says so itself, later
            continue
        if not known:
            where = folder_paths.get_folder_paths("vae")[0]
            raise FileNotFoundError(f"{name} was not found: download it (1.4 GB) from {WAN} and put it in {where}, then refresh the page. Without it, the finished clip could not be decoded."
                                    if Path(name.replace("\\", "/")).name == Path(WAN).name else
                                    f"{name} was not found. Choose another file in 'Load VAE': the clip needs {Path(WAN).name}. To get it, download it (1.4 GB) from {WAN} and put it in {where}, then refresh the page.")


def _texts():
    """The text encoder's files that fit, the one we use first."""
    import folder_paths
    listed, = _ask({"ComfyUI's list of text_encoders": lambda: folder_paths.get_filename_list("text_encoders")})
    names = [n for n in listed or () if "qwen3.5" in n.lower() and "27b" in n.lower() and n.endswith(".safetensors")]
    return sorted(names, key=lambda n: ("w4a8" not in n.lower(), n)) or [QWEN]


def _empty_card():
    """Moves ComfyUI's models off the card."""
    import gc
    from comfy import model_management as mm
    mm.throw_exception_if_processing_interrupted()
    mm.unload_all_models()
    gc.collect()
    mm.soft_empty_cache()
    return mm


def encode_prompts(text_encoder, prompts, node_id=None, references=None):
    """[tokens, 5120] of every prompt. All go through the text encoder in one pass, each with the same references."""
    import folder_paths
    from comfy.utils import ProgressBar
    from .engine import report, references as R
    from .engine.text import IMAGE, _size, encode
    start, groups = time.time(), () if references is None else R.bundle(references).groups
    R.check(groups)
    smaller = [f"ref_{i} at {w} x {h} instead of {g.image.shape[1]} x {g.image.shape[0]}" for i, g in enumerate(groups, 1) if g.kind == "image" for w, h in [_size(1, g.image.shape[1], g.image.shape[0], *IMAGE)]
               if w * h < .9 * g.image.shape[0] * g.image.shape[1]]                 # not for the few pixels of rounding
    if smaller:
        _say(node_id)(f"Reference pictures: {sum(g.kind == 'image' for g in groups)}. The text encoder sees {', '.join(smaller)}.")
    path, mm = folder_paths.get_full_path_or_raise("text_encoders", text_encoder), _empty_card()
    bar = ProgressBar(1, node_id=node_id)
    try:
        texts = encode(path, prompts, mm.get_torch_device(), mm.throw_exception_if_processing_interrupted, lambda done, total: bar.update_absolute(done, total), groups)
        report.parts["text_seconds"] = time.time() - start
        return texts
    finally:
        mm.soft_empty_cache()


def conditioning(texts, **more):
    """[tokens, 5120] of every prompt -> one CONDITIONING. A batch of clips takes them in turn."""
    return [[texts[0][None].float(), {**({TEXTS: texts} if len(texts) > 1 else {}), **more}]]


def _embeddings(text):
    """What _embedding() gives, for every prompt in it."""
    if isinstance(text, dict):
        return list(text.get("texts") or [text["text"]])
    if isinstance(text, (list, tuple)) and len(text) == 1:
        return list(text[0][1].get(TEXTS) or text[0][0])
    return [_embedding(text)]


def _embedding(text):
    """[tokens, 5120] from ComfyUI's CONDITIONING, or from the text nodes of ComfyUI-MAGI2Wrapper (a tensor) and MAGI-2-ComfyUI (a dict)."""
    many = "This sampler makes one clip from one prompt. Connect a single prompt."
    if isinstance(text, dict):
        if len(text.get("texts") or ()) > 1:
            raise ValueError(many)
        return text["text"]
    if isinstance(text, (list, tuple)):
        if len(text) != 1 or len(text[0][0]) != 1 or TEXTS in text[0][1]:
            raise ValueError(many)
        return text[0][0][0]
    return text


def _say(node_id):
    """Writes a line into the log and under the node."""
    def say(line):
        log.info(line)
        try:
            from server import PromptServer
            PromptServer.instance.send_progress_text(line, node_id)
        except Exception:                                            # only a message under the node
            pass
    return say


def _is_picture(frame):
    return frame is not None and frame.shape[-1] in (3, 4) and not (frame.shape[0] == 48 and frame.shape[1] == 1)


def _samples(samples):
    """A list with (video [48, T, h, w] normalised, sound [tokens, 64], fps, path of the sound's statistics) of every clip, also from a LATENT with video and sound."""
    if not isinstance(samples, dict) or is_theirs(samples):
        return clips(samples)
    from comfy.latent_formats import Wan22
    from .engine.official import clip_fps
    if not getattr(samples["samples"], "is_nested", False):
        raise ValueError("This latent has no sound. Use 'VAE Decode', or connect the latent of a MAGI-2 sampler.")
    video, sound = samples["samples"].unbind()[:2]
    fps = clip_fps(video.shape[2], sound.shape[2])
    return [Samples.of(v, s.T.float().contiguous(), fps, **carried(samples)) for v, s in zip(Wan22().process_in(video.float()), sound)]


SEED = "The random numbers that the clip starts from. The same seed gives exactly the same clip only with the same version of these nodes on the same kind of card: other cards round differently."
NEEDS_VAE = "A picture in first_frame or last_frame needs a VAE: connect 'Load VAE' with wan2.2_vae.safetensors."
WRONG_VAE = "This VAE does not fit. Load wan2.2_vae.safetensors."


class MAGI2HomeLoadModel:
    CATEGORY = "MAGI-2 Home"
    RETURN_TYPES = ("MAGI2_HOME_MODEL",)
    RETURN_NAMES = ("model",)
    OUTPUT_TOOLTIPS = ("For 'MAGI-2 Home Sampler', which loads it.",)
    FUNCTION = "load"
    DESCRIPTION = "Chooses the files and the memory for the full MAGI-2."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "experts": (*_names("experts"), {"default": AUTO, "display_name": "model", "tooltip": "Leave it at auto: it finds the file that you have. Our file if it is there, otherwise the smallest of Alisson's, because it is read fastest. Unfinished downloads are left out. The report names the file. magi2_1-2-4bit holds the whole model. With separate files, choose the 1-bit file; the others are found beside it. The QTIP and 4-bit (w4a8) files of Alisson's MAGI-2-ComfyUI work too: their bits are fixed, so quality and bits change nothing. Read during every step: keep it on your fastest SSD."}),
            "trunk": (*_names("trunk"), {"default": AUTO, "advanced": True, "tooltip": "The 4% of the model outside the experts. auto: from the model file, otherwise the installed trunk file."}),
            "ram_gb": ("INT", {"display_name": "ram_gb (0: auto)", "default": 0, "min": 0, "max": 10000, "tooltip": "Leave it at 0. Then the model uses all RAM that is free, minus room for the rest of the PC. Your own: GB of RAM for the experts. More is faster. It stays reserved for the next clip. Lower it if other programs run out of RAM."}),
            "trunk_layers": ("INT", {"display_name": "trunk_layers (-1: auto)", "default": -1, "min": -1, "max": 40, "advanced": True, "tooltip": "How many of the trunk's 40 layers stay on the card. The others wait in RAM. -1: as many as fit."}),
        }, "optional": {
            "card_gb": ("FLOAT", {"display_name": "card_gb (-1: auto)", "default": -1.0, "min": -1.0, "max": 10000.0, "step": 0.5, "advanced": True, "tooltip": "GB of the card for experts that stay there. -1: what is left beside the trunk layers and a safe margin."}),
            "ssd_gb_s": ("FLOAT", {"display_name": "ssd_gb_s (0: auto)", "default": 0.0, "min": 0.0, "max": 100.0, "step": 0.1, "advanced": True, "tooltip": "Reading speed of the SSD in GB/s. 0: measured for 1.5 seconds, once, and remembered."}),
            "read_ahead": (["auto", "on", "off"], {"default": "auto", "advanced": True, "tooltip": "Reserve the RAM and start reading the experts while the text is encoded. auto: only if the RAM is enough for both, otherwise encoding becomes very slow."}),
            "retries": ("INT", {"default": 3, "min": 0, "max": 100, "advanced": True, "tooltip": "New tries when the card's memory runs out, each with 2.5 GB less for the experts. Finished steps are kept."}),
            "unload_models": ("BOOLEAN", {"default": True, "advanced": True, "tooltip": "Move ComfyUI's other models off the card before sampling."}),
            "self_test": ("BOOLEAN", {"default": True, "advanced": True, "tooltip": "Test the card's arithmetic before the first clip, and again after a new driver, card, PyTorch or version of these nodes."}),
            "keep_timings": ("BOOLEAN", {"default": True, "advanced": True, "tooltip": "Add one line per finished clip, and one per decoded clip, to magi2_home/runs.jsonl in ComfyUI's user folder: size, settings, times. No prompt, no file names. It stays on this PC; the time estimate learns from it."}),
            "keep_free_gb": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10000.0, "step": 0.25, "advanced": True, "tooltip": "GB of the card that stay free for the screen and other programs. If they take more during a clip, raise it."}),
            "min_bits": (["auto", "1", "2", "4"], {"default": "auto", "advanced": True, "tooltip": "No effect with Alisson's files. The fewest bits per weight that an expert may get in a step. auto: 1, or 2 with a LoRA and fewer than 10 steps, where experts at 1 bit left coloured streaks. "
                                                                                     "auto does not change bits that you wrote yourself. 2 or 4 also raises those, and more is read from the SSD."}),
            "piece_tokens": ("INT", {"display_name": "piece_tokens (0: auto)", "default": 0, "min": -1, "max": 10000000, "advanced": True, "tooltip": "How many tokens of a clip the card computes at once. 0: auto, the whole clip if it fits, otherwise pieces. -1: always the whole clip. Smaller pieces need less of the card and take longer; the clip stays the same. Rounded to 128. 5 s at 896x512 has about 30,000 tokens."}),
            "waiting_tokens": ("INT", {"display_name": "waiting_tokens (-1: auto)", "default": -1, "min": -1, "max": 10000000, "advanced": True, "tooltip": "Only with piece_tokens above 0. How many tokens wait in RAM while the card computes others, 49 KB each. More frees more of the card and takes longer. -1: as many as needed."}),
            "trunk_from_ssd": (["auto", "off"], {"default": "auto", "advanced": True, "tooltip": "auto: trunk layers that fit neither on the card nor in RAM are read from the SSD in every step. That takes longer; the clip stays the same."}),
        }}

    @classmethod
    def VALIDATE_INPUTS(cls, experts):                               # ComfyUI repeats the message for every argument named here
        from comfy import model_management as mm
        from .engine.settings import SetupError, check_card
        try:
            check_card(mm.get_torch_device())                        # first: nobody should download 318 GB for a PC that cannot run it
        except SetupError as e:
            return str(e)
        try:
            if experts is not None:                                  # None: a wire
                _files(experts, AUTO)
        except (RuntimeError, FileNotFoundError) as e:
            return str(e)
        return True

    @classmethod
    def IS_CHANGED(cls, experts=None, trunk=AUTO, **settings):
        """ComfyUI keeps what load() gave. With auto, a new or deleted file can change it."""
        try:
            return str(_files(experts, trunk)) if AUTO in (experts, trunk) and experts else ""
        except (RuntimeError, FileNotFoundError):                    # load() says it
            return ""

    def load(self, experts, trunk, ram_gb, trunk_layers, card_gb=-1., ssd_gb_s=0., read_ahead="auto", retries=3, unload_models=True, self_test=True, keep_timings=True, keep_free_gb=1., min_bits="auto",
             piece_tokens=0, waiting_tokens=-1, trunk_from_ssd="auto"):
        from .engine.settings import by_hand
        name, left = _best(_found("experts")) if experts == AUTO else (experts, [])
        weights = f"Model file: {name}" + (f" (chosen by auto{'; unfinished or not readable: ' + ', '.join(left) if left else ''})" if experts == AUTO else "")
        experts, trunk = _files(name or AUTO, trunk)
        return (dict(experts=experts, trunk=trunk, weights=weights, ram_gb=ram_gb or None, trunk_layers=None if trunk_layers < 0 else trunk_layers, card_gb=None if card_gb < 0 else card_gb,
                     ssd_gb_s=ssd_gb_s or None, options=dict(read_ahead=read_ahead, retries=retries, keep_free_gb=keep_free_gb, **by_hand(piece_tokens, waiting_tokens, trunk_from_ssd)), unload_models=unload_models, self_test=self_test, keep_timings=keep_timings,
                     min_bits=None if min_bits == "auto" else int(min_bits)),)


NO_LORA = "The LoRA {} was not found. Put it in models/loras or models/magi2/loras and refresh the page, or choose another one."


class _Loras(dict):
    """Name -> path. For the files of ComfyUI's list, ComfyUI is asked for the path only when it is needed: thousands of them on a network drive would take long."""
    def get(self, name, default=None):
        import folder_paths
        return folder_paths.get_full_path("loras", name) or default if name in self and self[name] is None else super().get(name, default)


def _all_loras(folder):
    """The LoRAs in a folder, on all levels. Links to folders are not followed."""
    result = []

    def look(names, below):
        for name, is_folder in sorted(names.items()):
            if is_folder == "folder":
                look(_inside(os.path.join(folder, below, name)), os.path.join(below, name))
            elif not is_folder and name.lower().endswith(".safetensors"):
                result.append(os.path.join(below, name))
    look(_top(folder), "")
    return result


def _loras():
    """The files in models/loras, then those in models/magi2/loras."""
    import folder_paths
    folders = [str(root / "loras") for root in _roots()]
    listed, *own = _ask({"ComfyUI's list of loras": lambda: folder_paths.get_filename_list("loras"), **{folder: partial(_all_loras, folder) for folder in folders}})
    result = _Loras.fromkeys(listed or ())
    for folder, names in zip(folders, own):
        for name in names or ():
            result.setdefault(os.path.join("magi2", name), os.path.join(folder, name))
    return result


def _with_lora(loras, lora_name, strength_model, skip_layers="", first_step=1, last_step=10000, sound_strength="same"):
    """The list of LoRAs with one more."""
    from .engine.lora import check, spec_of
    path = _loras().get(lora_name)
    if path is None:
        raise FileNotFoundError(NO_LORA.format(lora_name))
    check(path)
    steps = dict(first=int(first_step)) if first_step > 1 else {}
    if last_step < 10000:
        steps["last"] = int(last_step)
    return [*loras, spec_of(path, strength_model, sound_strength, skip_layers, **steps)]


class MAGI2HomeLoadLoRA:
    CATEGORY = "MAGI-2 Home"
    RETURN_TYPES = ("MAGI2_HOME_MODEL",)
    RETURN_NAMES = ("model",)
    OUTPUT_TOOLTIPS = ("For 'MAGI-2 Home Sampler', 'MAGI-2 Home for KSampler' or another LoRA.",)
    FUNCTION = "load"
    DESCRIPTION = "Adds a LoRA made for MAGI-2. Connect several in a row to combine them."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MAGI2_HOME_MODEL",),
            "lora_name": (list(_loras()), {"tooltip": "From models/loras or models/magi2/loras."}),
            "strength_model": ("FLOAT", {"default": 1.0, "min": -100.0, "max": 100.0, "step": 0.01, "tooltip": "How strongly the LoRA changes the model. 0 switches it off. To give the sound another strength, see sound_strength."}),
        }, "optional": {
            "skip_layers": ("STRING", {"advanced": True, "default": "", "tooltip": "Layers of the model, 0 to 39, that this LoRA leaves unchanged, such as 0,1,38,39 or 0-1,38-39. 38:0.5 gives layer 38 half of the strength. "
                                       "auto: leaves out the layers known to do harm, 0 and 1 in Alissonerdx's DMD2 v3 and v4, none in other files. Empty: it changes all it was made for."}),
            "first_step": ("INT", {"advanced": True, "default": 1, "min": 1, "max": 10000, "tooltip": "The LoRA works from this step on. The steps before it run without it and are as long as in a clip of 16 steps. "
                                   "With a LoRA for few steps, 5 of 10 steps kept the cuts hard that 1 of 8 made soft. Only the scheduler 'simple' changes the length of the steps. 1: from the start."}),
            "last_step": ("INT", {"advanced": True, "default": 10000, "min": 1, "max": 10000, "tooltip": "The LoRA works up to this step. The steps after it run without it. 10000: to the end."}),
            "sound_strength": ("STRING", {"advanced": True, "default": "same", "tooltip": "How strongly the LoRA changes the sound: voices, noises, music. same: as strength_model. "
                                          "Or a number: if the sound is good but the picture too harsh, lower strength_model and write the old number here."}),
        }}

    @classmethod
    def VALIDATE_INPUTS(cls, lora_name, skip_layers="", sound_strength="same"):
        from .engine.lora import layer_shares, sound_number
        try:                                                         # None: a wire
            layer_shares(skip_layers or "")
            sound_number("same" if sound_strength is None else sound_strength)
        except ValueError as e:
            return str(e)
        return lora_name is None or lora_name in _loras() or NO_LORA.format(lora_name)

    def load(self, model, lora_name, strength_model, skip_layers="", first_step=1, last_step=10000, sound_strength="same"):
        return (dict(model, loras=_with_lora(model.get("loras", ()), lora_name, strength_model, skip_layers, first_step, last_step, sound_strength)),)


class MAGI2HomeTextEncode:
    CATEGORY = "MAGI-2 Home"
    RETURN_TYPES = (TEXT_TYPES,)
    RETURN_NAMES = ("text",)
    OUTPUT_TOOLTIPS = ("The encoded prompt, for the samplers of all three MAGI-2 packs.",)
    FUNCTION = "encode"
    DESCRIPTION = "Encodes the prompt with Qwen3.5-27B, one layer at a time: about 1 GB of the card, almost no RAM."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "text_encoder": (_texts(), {"tooltip": "Qwen3.5-27B, from models/text_encoders."}),
            "prompt": ("STRING", {"multiline": True, "dynamicPrompts": True, "tooltip": "What happens, one thing after the other. What the camera does. What one hears. References are called ref_1, ref_2, or @Image1, @Video1, @Audio1."}),
        }, "optional": {
            "references": ("MAGI2_REFERENCES,MAGI2_REF_SPEC", {"tooltip": "The pictures, videos and sounds that the prompt speaks of. Connect them to 'MAGI-2 Home Encode References' too."}),
        }, "hidden": {"node_id": "UNIQUE_ID"}}

    @classmethod
    def VALIDATE_INPUTS(cls, text_encoder):
        import folder_paths
        if folder_paths.get_full_path("text_encoders", text_encoder) is None:
            return f"{text_encoder} was not found: download it{SIZES.get(text_encoder, '')} from https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI and put it in {folder_paths.get_folder_paths('text_encoders')[0]}, then refresh the page."
        return True

    def encode(self, text_encoder, prompt, references=None, node_id=None):
        return (Text.of(conditioning(encode_prompts(text_encoder, [prompt], node_id, references)), [prompt]),)


class MAGI2HomeSampler:
    DEPRECATED = True                                                # hidden in the search, but saved workflows keep working. Its successors are in engine/official.py
    CATEGORY = "MAGI-2 Home"
    RETURN_TYPES = ("LATENT", "MAGI2_SAMPLES", "STRING")
    RETURN_NAMES = ("latent", "samples", "report")
    OUTPUT_TOOLTIPS = ("The video alone, for ComfyUI's own latent nodes and 'VAE Decode' with the Wan 2.2 VAE.", "Video and sound, for 'MAGI-2 Home Decode'.",
                       "What every step read and how long it took, what was chosen automatically, and which setting changes it. Connect 'Preview as Text'.")
    FUNCTION = "sample"
    DESCRIPTION = "Generates video and sound together from a text, and from a first picture if you connect one."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MAGI2_HOME_MODEL",),
            "text": ("CONDITIONING,MAGI2_TEXT,MAGI2_COND", {"lazy": True}),       # see check_lazy_status
            "width": ("INT", {"default": 896, "min": 64, "max": 16384, "step": 16, "tooltip": "In pixels. 896 x 512 is the size we tested most. Larger needs more of the card's memory."}),
            "height": ("INT", {"default": 512, "min": 64, "max": 16384, "step": 16}),
            "seconds": ("FLOAT", {"default": 5.0, "min": 0.1, "max": 3600.0, "step": 0.1, "tooltip": "Rounded up to the next length the model can make."}),
            "fps": ([12.5, 25.0], {"default": 12.5, "tooltip": "Frames per second. 25 doubles the frames to compute."}),
            "steps": ("INT", {"default": 16, "min": 1, "max": 10000, "tooltip": "The model is made for 16. Fewer are for quick tests. Not used if sigmas is connected."}),
            "seed": ("INT", {"default": 42, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True, "tooltip": SEED}),
            "quality": (["fast", "balanced", "best"], {"default": "balanced", "tooltip": "How precisely the experts are read, in bits per weight. No effect with Alisson's files. fast: 1.4, judged in two scenes only. "
                                                                                        "balanced: 1.58. best: 2.25, reads 40% more. Not used if bits is a number or a plan."}),
            "bits": ("STRING", {"default": "auto", "advanced": True, "tooltip": "No effect with Alisson's files. auto: as quality says. Your own: a number from 1 to 4 (the first step then takes 1; we tested 1.4 and more), or a plan for all steps such as 1*1+2.25*15. "
                                                                       "rise: more than quality where the SSD is fast enough. Takes longer, and the same seed then gives another clip on another PC."}),
            "video_shift": ("FLOAT", {"default": 7.0, "min": 0.1, "max": 1000.0, "step": 0.1, "advanced": True, "tooltip": "Higher: more steps at high noise."}),
            "audio_shift": ("FLOAT", {"default": 3.0, "min": 0.1, "max": 1000.0, "step": 0.1, "advanced": True, "tooltip": "The same for the sound."}),
        }, "optional": {
            "first_frame": ("IMAGE,MAGI2_FRAME,MAGI2_FIRST_FRAME", {"tooltip": "Experimental. The clip starts with this picture, cropped to its shape."}),
            "vae": ("VAE", {"tooltip": "The Wan 2.2 VAE. Needed when first_frame is a picture."}),
            "sigmas": ("SIGMAS", {"tooltip": "Your own noise levels, from 1 to 0. Replaces steps and video_shift."}),
        }, "hidden": {"node_id": "UNIQUE_ID", "graph": "PROMPT"}}

    def __init__(self):
        self.session = None                                          # holds the RAM share between two clips

    def _begin(self, model, seconds, fps, steps, bits, video_shift, audio_shift, node_id, sigmas=None, levels=None, **size):
        """Frees the card. Returns the session and its settings. levels: noise levels of video and sound, instead of steps, shifts and sigmas."""
        from comfy import model_management as mm
        from dataclasses import replace
        from .engine import settings as S
        from .engine.layout import SHIFT
        from .engine.steps import schedule
        from .engine.when import short_steps

        fps, short = float(fps), short_steps(model.get("loras"))
        try:
            levels = levels or schedule(steps, video_shift, audio_shift, None if sigmas is None else sigmas.flatten().tolist(), short)
        except ValueError as e:
            raise S.SetupError(str(e)) from None
        bits = S.fixed_bits(bits, len(levels[0]) - 1, levels[0][0])
        device = mm.get_torch_device()
        S.check_card(device)
        S.name_card(device)
        if S.few_bits(bits):
            S.not_tested(S.few_bits(bits))
        try:
            from .engine.session import Session
        except ImportError as e:
            from .engine.system import UNTESTED, WINDOWS
            raise RuntimeError(f"A part of PyTorch is missing: {e}. The sampler needs PyTorch with CUDA 12.8 or newer." + (f"\n{UNTESTED}" if WINDOWS else "")) from e
        model = dict(model)
        self.keep_timings, _ = model.pop("keep_timings", True), model.pop("small", None)          # small: the caller makes it, see engine/small.py
        weights = model.pop("weights", None)                         # for the log and the report, once per run
        if weights and S.note(weights, lambda *a: None):
            log.info(weights)
        if model.pop("unload_models", True):
            _empty_card()

        say = _say(node_id)
        import folder_paths
        from .engine import selftest
        S.speeds_file = str(Path(folder_paths.get_user_directory()) / "magi2_home" / "ssd.json")
        test = model.pop("self_test", True)
        if test:
            selftest.check(device, str(Path(folder_paths.get_user_directory()) / "magi2_home_selftest.json"), say)
        if test and any(l["strength"] for l in model.get("loras", ())):       # it takes another way through the kernels
            selftest.check(device, str(Path(folder_paths.get_user_directory()) / "magi2_home_selftest_lora.json"), say, lora=True)
        options = model.get("options") or {}
        if options.get("attention") is not None:                     # it follows the clip's own noise schedule
            ours = short and max(abs(a - b) for a, b in zip(levels[0], schedule(len(levels[0]) - 1, video_shift, audio_shift, short=short)[0])) < 1e-6
            own = dict(shift=SHIFT if sigmas is not None else float(video_shift), lora=any(l["strength"] for l in model.get("loras", ())), short=short if ours else 0)
            model["options"] = {**options, "attention": replace(options["attention"], **own)}
        self.session = self.session or Session()
        return self.session, dict(model, **size, seconds=seconds + STILL / fps, fps=fps, levels=levels, bits=bits, device=device, say=say)

    def _end(self, session):
        """After session.run(): the text of the 'report' output. Also keeps the timings, unless that is switched off."""
        import folder_paths
        import torch
        from .engine import report
        text_seconds, report.parts["text_seconds"], report.parts["file"] = report.parts["text_seconds"], None, None
        if self.keep_timings:
            file = Path(folder_paths.get_user_directory()) / "magi2_home" / "runs.jsonl"
            try:
                card = torch.cuda.get_device_properties(torch.cuda.current_device())
                for i, r in enumerate(session.reports):
                    report.keep(r, str(file), card=card.name, card_total_gb=card.total_memory / 1e9, text_seconds=None if i else text_seconds)
                report.parts["file"] = str(file)
                log.info("Timings of this clip added to %s. To switch this off: keep_timings in 'MAGI-2 Home Load Model'.", file)
            except OSError as e:
                log.warning("The timings of this clip could not be written to %s: %s", file, e)
        from .engine.settings import told
        return report.add("\n\n\n".join(report.text(r) for r in session.reports), told())

    def check_lazy_status(self, text=None, seed=0, node_id=None, graph=None, first_frame=None, vae=None, **settings):
        """ComfyUI calls this before it encodes the text. The first step does not depend on the prompt, so its reading starts now;
        and a wrong setting shows at once."""
        from comfy import model_management as mm
        look_ahead(graph, node_id)
        if text is not None:
            return []
        if vae is None and _is_picture(first_frame):
            raise ValueError(NEEDS_VAE)
        if first_frame is not None and (first_frame.shape[-1] not in (3, 4) or tuple(first_frame.shape[:2]) == (48, 1)):
            frame_size("first_frame", first_frame, settings["width"], settings["height"])
        session, settings = self._begin(node_id=node_id, **settings)
        from .engine.settings import TEXT_FILE, TEXT_OWN
        session.prepare(**settings, check=mm.throw_exception_if_processing_interrupted, text_gb=TEXT_OWN if own_encoder(graph, node_id) else TEXT_FILE)
        return ["text"]

    def sample(self, text, seed, node_id=None, graph=None, first_frame=None, vae=None, **settings):
        from comfy import model_management as mm
        from comfy.latent_formats import Wan22
        from comfy.utils import ProgressBar

        text = _embedding(text)
        from .engine.inputs import latent_frame
        notes = []
        frames = {} if first_frame is None else {0: latent_frame("first_frame", first_frame, vae, settings["width"], settings["height"], "crop", _say(node_id), notes)}
        from .engine.settings import note
        from .engine.when import length_note, short_steps
        if settings.get("sigmas") is None:
            notes.append(length_note(settings["steps"], short_steps(settings["model"].get("loras"))))
        for line in filter(None, notes):
            note(line)
        choice, shifts = settings["model"].get("small"), (settings["video_shift"], settings["audio_shift"])
        session, settings = self._begin(node_id=node_id, **settings)
        small = None
        if choice:
            from .engine.layout import lengths, noise
            from .engine.small import for_clips
            (t, a), size = lengths(settings["seconds"], settings["fps"]), (settings["height"] // 16, settings["width"] // 16)
            if settings["levels"][0][0] == 1:
                small = for_clips(choice, noise((48, t, *size), seed, "base_video", "cpu")[None], None, settings["levels"], [noise((a, 64), seed, "base_audio", "cpu")], frames, shifts, mm.get_torch_device(), mm.throw_exception_if_processing_interrupted)
            else:
                from .engine.settings import changed
                changed("Small steps: none, because the sigmas of this old sampler begin below 1. Use 'MAGI-2 Home Sampler'.")
        check, bar = mm.throw_exception_if_processing_interrupted, ProgressBar(1, node_id=node_id)

        def progress(done, total, clean):
            bar.update_absolute(done, total)
            if clean is not None and done < total:
                player.show(clean if isinstance(clean, list) else [clean], settings["fps"])

        from .engine.preview import Player
        with Player(node_id) as player:
            video, sound = session.run(text, seed=seed, frames=frames, check=check, progress=progress, **({"small": small} if small else {}), **settings)
        mm.soft_empty_cache()
        stats = HERE / "engine" / "audio_latent_stats.safetensors"
        return {"samples": Wan22().process_out(video.float()[None])}, Samples.of(video, sound, settings["fps"], stats, STILL), self._end(session)


class MAGI2HomeDecode:
    CATEGORY = "MAGI-2 Home"
    RETURN_TYPES = ("IMAGE", "AUDIO", "FLOAT")
    RETURN_NAMES = ("images", "audio", "fps")
    OUTPUT_TOOLTIPS = ("The frames.", "The sound, as long as the frames. Your own sound from guide_audio comes back unchanged.", "Frames per second.")
    FUNCTION = "decode"
    INPUT_IS_LIST, OUTPUT_IS_LIST = True, (True, True, True)           # the nodes after this one run once for every clip
    DESCRIPTION = "Decodes video and sound. Connect all three outputs to 'Create Video'. Several clips become several videos."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"samples": ("MAGI2_SAMPLES,LATENT", {"tooltip": "Video and sound from the sampler. Either of its outputs fits."}), "vae": ("VAE", {"tooltip": "The Wan 2.2 VAE: wan2.2_vae.safetensors."})},
                "optional": {"video": (["all", *map(str, range(1, 17))], {"default": "all", "advanced": True, "tooltip": "If the sampler made several videos: which one to decode. all: every one, each as its own video."}),
                             "drop_last_frames": ("BOOLEAN", {"default": True, "advanced": True, "tooltip": "The last two frames nearly stand still, four with a last_frame. They are made in addition and removed here, and so is the beginning that a last_frame without a first_frame needs. Nothing is removed from clips of the other MAGI-2 packs, which make none."})}}

    @classmethod
    def VALIDATE_INPUTS(cls):
        try:
            _part("ear_vae.pyt", "makes the sound")
        except FileNotFoundError as e:
            return str(e)
        return True

    def decode(self, samples, vae, video=("all",), drop_last_frames=(True,)):
        clip, clips = 0 if video[0] == "all" else int(video[0]), [c for s in samples for c in _samples(s)]
        if clip > len(clips):
            raise ValueError("There is only 1 video. Set 'video' to 1 or to all." if len(clips) == 1 else f"There are only {len(clips)} videos. Set 'video' to a number from 1 to {len(clips)}, or to all.")
        return tuple(list(x) for x in zip(*(self._decode(c, vae[0], drop_last_frames[0]) for c in (clips if clip == 0 else [clips[clip - 1]]))))

    def _decode(self, samples, vae, drop_last_frames):
        from .engine.loader import fewer_threads
        with fewer_threads():
            return self._decode_one(samples, vae, drop_last_frames)

    def _decode_one(self, samples, vae, drop_last_frames):
        import torch
        from comfy.latent_formats import Wan22
        from comfy.utils import ProgressBar
        from .engine.ear_vae import decode
        from .engine import frames, inputs, report
        from .engine.rescue import Rescue
        from .engine.settings import free_ram_gb
        start = time.time()
        file, mm = _part("ear_vae.pyt", "makes the sound"), _empty_card()
        video, sound, fps, stats = samples
        if getattr(vae, "latent_channels", 48) != 48:
            raise ValueError(WRONG_VAE)
        bar, least = ProgressBar(1), video.shape[1] * 4 * video.shape[2] * video.shape[3] * 256 * 3 * 2 / 1e9            # GB of the frames with 16 bits
        with Rescue(samples, risky=least > .8 * free_ram_gb()):
            images, how = frames.decode(vae, Wan22().process_out(video.float()[None]), mm.throw_exception_if_processing_interrupted, lambda done, total: bar.update_absolute(done, total))
            if how:
                log.info("Decode: %s", how)
            _empty_card()
            try:
                with torch.inference_mode():
                    wave = decode(file, stats, sound, mm.get_torch_device(), interrupt=mm.throw_exception_if_processing_interrupted)
            finally:
                mm.soft_empty_cache()
        if report.parts["file"]:
            try:
                report.keep(dict(part="decode", width=images.shape[2], height=images.shape[1], frames=len(images), decode_seconds=time.time() - start), report.parts["file"],
                            card=torch.cuda.get_device_name())
            except (OSError, RuntimeError, AssertionError) as e:
                log.warning("The time of decoding could not be written to %s: %s", report.parts["file"], e)
        if drop_last_frames:
            if samples.still == 3:                                  # a clip made with 2.2.0 and a last picture: of its four frames, the first is blended with the clip, the last is the picture itself
                images[-4] = images[-1]
            images = images[samples.lead:max(samples.lead + 1, len(images) - samples.still)]    # after decoding: with one latent less, the frames before would change too
        start = samples.lead / fps if drop_last_frames else 0
        wave, rate = inputs.own_sound(samples.own, sound, wave, start + len(images) / fps)
        start = round(start * rate)
        return images, {"waveform": wave[..., start:start + round(len(images) * rate / fps)], "sample_rate": rate}, fps


from .engine.rescue import MAGI2HomeLoadLatent  # noqa: E402

NODE_CLASS_MAPPINGS = {"MAGI2HomeLoadModel": MAGI2HomeLoadModel, "MAGI2HomeLoadLoRA": MAGI2HomeLoadLoRA, "MAGI2HomeTextEncode": MAGI2HomeTextEncode, "MAGI2HomeSampler": MAGI2HomeSampler, "MAGI2HomeDecode": MAGI2HomeDecode, "MAGI2HomeLoadLatent": MAGI2HomeLoadLatent}
NODE_DISPLAY_NAME_MAPPINGS = {"MAGI2HomeLoadModel": "MAGI-2 Home Load Model", "MAGI2HomeLoadLoRA": "MAGI-2 Home Load LoRA", "MAGI2HomeTextEncode": "MAGI-2 Home Text Encode",
                              "MAGI2HomeSampler": "MAGI-2 Home Sampler (old)", "MAGI2HomeDecode": "MAGI-2 Home Decode", "MAGI2HomeLoadLatent": "MAGI-2 Home Load Latent"}
