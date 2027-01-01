"""Pictures, videos and sounds by their path, for `files` of 'MAGI-2 Home References': one per line. They are only ever opened as media.
A full path tells about a PC, so our own files, such as the clips of 'Save Clip', keep the workflow without it."""
import json, ntpath, os, posixpath, re

from .settings import SetupError

NODE, INPUT = "MAGI2HomeReferences", "files"
KINDS = {"image": "png jpg jpeg jfif webp bmp gif tif tiff avif heic", "video": "mp4 mov mkv webm avi m4v mpg mpeg wmv flv ts mts m2ts ogv", "audio": "wav mp3 flac ogg oga opus m4a aac aif aiff wma"}
KIND = {f".{end}": kind for kind, ends in KINDS.items() for end in ends.split()}


def _bare(line):
    """Windows' "Copy as path" puts a path in quotation marks."""
    return line.strip().strip("\"'").strip()


def lines(text):
    """The paths in this text."""
    return [line for line in map(_bare, (text or "").splitlines()) if line]


def kind(path):
    """"image", "video" or "audio", by the end of the name. None: something else."""
    return KIND.get(os.path.splitext(path)[1].lower())


def private(path):
    """Whether it names folders of this PC."""
    return path.startswith("~") or posixpath.isabs(path) or ntpath.isabs(path) or bool(ntpath.splitdrive(path)[0])


def network(path):
    """Windows logs in at the server of such a path as soon as it is looked at, and a workflow can come from anybody. ComfyUI's own nodes open nothing outside of its folders."""
    path = path.replace("/", "\\")
    return os.name == "nt" and path.startswith(("\\\\", "\\??\\")) and not re.match(r"\\\\\?\\[A-Za-z]:\\", path)


def find(text):
    """[(kind, full path)] of every line. A name alone lies in ComfyUI's folder `input`."""
    import folder_paths
    found = []
    for i, line in enumerate(lines(text), 1):
        line = os.path.expanduser(line)
        if network(line):
            raise SetupError(f"`{INPUT}`, line {i}: network paths don't work here. Give the network folder a drive letter in Windows, then write Z:\\…")
        path = os.path.join(folder_paths.get_input_directory(), line)
        if not os.path.isfile(path):
            raise SetupError(f"`{INPUT}`, line {i}: {ntpath.basename(line)} was not found. Write its full path, or put it into ComfyUI's folder input.")
        if kind(path) is None:
            raise SetupError(f"`{INPUT}`, line {i}: {ntpath.basename(line)} is not a picture, video or sound that this node can read. Write the path of another file.")
        found.append((kind(path), path))
    return found


def state(text):
    """Changes when one of the files does."""
    return [(path, os.stat(path).st_mtime_ns, os.stat(path).st_size) for _, path in find(text)]


def load(kind, path):
    """What 'Load Image', 'Load Video' or 'Load Audio' gives."""
    try:
        if kind == "image":
            import numpy as np, torch
            from PIL import Image, ImageOps
            with Image.open(path) as file:
                return torch.from_numpy(np.asarray(ImageOps.exif_transpose(file).convert("RGB")).copy())[None].float() / 255
        if kind == "video":
            from comfy_api.latest import InputImpl
            video = InputImpl.VideoFromFile(path)
            video.get_dimensions()                                   # a broken file is noticed here
            return video
        from comfy_extras.nodes_audio import load as read
        wave, rate = read(path)
        return dict(waveform=wave[None], sample_rate=rate)
    except Exception as e:
        raise SetupError(f"`{INPUT}`: {os.path.basename(path)} can't be read as {dict(image='a picture', video='a video', audio='a sound')[kind]} ({type(e).__name__}). Choose another file, or convert this one.") from None


def number(refs):
    """The number of the first file: after the highest input that is connected."""
    return max((int(n.rsplit("_", 1)[1]) for n, v in refs.items() if v is not None), default=0) + 1


def add(refs, text, say=lambda text: None):
    """refs, {"ref_1": …}, with the files behind them."""
    out, first = dict(refs), number(refs)
    for i, (what, path) in enumerate(find(text), first):
        out[f"ref_{i}"] = load(what, path)
        say(f"ref_{i}: {dict(image='the picture', video='the video', audio='the sound')[what]} in line {i - first + 1} of `{INPUT}`")
    return out


# ---- what a saved clip says

def _without(text):
    return "\n".join(line for line in text.splitlines() if _bare(line) and not private(_bare(line)))


def shared(graph, extra):
    """ComfyUI's PROMPT and EXTRA_PNGINFO as they go into a file: without the full paths in `files`. The run's own copies stay as they are."""
    texts, there = {}, lambda text: isinstance(text, str) and any(map(private, lines(text)))
    for node in (graph or {}).values():
        if isinstance(node, dict) and node.get("class_type") == NODE:
            given = (node.get("inputs") or {}).get(INPUT)
            if isinstance(given, (list, tuple)) and given:           # from a node that holds the text
                given = [*((graph.get(str(given[0])) or {}).get("inputs") or {}).values()]
            texts.update({text: _without(text) for text in (given if isinstance(given, list) else [given]) if there(text)})
    if not texts and NODE not in json.dumps(extra or {}, default=str):
        return graph, extra

    def clean(x, mine=False):
        if isinstance(x, str):
            return texts[x] if x in texts else _without(x) if mine and there(x) else x
        if isinstance(x, dict):
            own = x.get("type") == NODE
            return {k: clean(v, mine or own and k == "widgets_values") for k, v in x.items()}
        return [clean(v, mine) for v in x] if isinstance(x, (list, tuple)) else x
    return clean(graph), clean(extra)
