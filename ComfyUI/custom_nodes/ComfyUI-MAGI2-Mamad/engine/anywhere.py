"""Model files that stay where they are: a full path is given once, on any drive, and from then on the file stands in the usual lists. web/anywhere.js asks for it, download.py --add does it without a page.
Noted in user/magi2_home/files.json. A workflow holds only the file's name, and only names of this note lead to a path. What a file is, its header says: nothing in it is run.
Every look at a drive goes through ask(), so that one that doesn't answer holds nothing up."""
import json
import logging
import os
import re
import struct
import threading
import time
from functools import partial
from urllib.parse import unquote, urlsplit

log = logging.getLogger("MAGI-2 Home")
# kind -> what the page calls it, ComfyUI's folder for it. None: none of ComfyUI's lists
KINDS = {"experts": ("weights", "diffusion_models"), "trunk": ("trunk", "diffusion_models"), "refiner": ("refiner", "diffusion_models"), "loras": ("LoRA", "loras"),
         "text_encoders": ("text encoder", "text_encoders"), "vae": ("VAE", "vae"), "sound": ("sound VAE", None), "latent_upscale_models": ("upscaler", "latent_upscale_models")}
INDEX, PLANES = "model.safetensors.index.json", ("planes.bin", "index.json")
TEXT_LAYERS = 62                                                     # of Qwen3.5-27B, as in text.py
HEADER, FILES, DEPTH, PATIENCE, SHORT = 100 << 20, 3000, 4, 20., 1.  # bytes, files and levels that a folder is searched for, seconds for a new path and for a list
MODELS = (".safetensors", ".sft", ".gguf", ".pt", ".pth", ".pyt", ".ckpt", ".bin")
BEGUN = (".part", ".partial", ".crdownload", ".download", ".aria2", ".incomplete", ".tmp")
ALIKE = re.compile(r"(adapters?|adapter_model|model|pytorch_model|pytorch_lora_weights|diffusion_pytorch_model|lora|weights)([-_.].*)?", re.I)         # says nothing alone: the folder's name goes with it
ask, forget = None, lambda what, default: None                       # nodes._ask, and what drops one of its answers
_lock, _read = threading.Lock(), [None, []]


class Unusable(ValueError):
    """Its text is for the user."""


# ---- the note

def _note():
    import folder_paths
    return os.path.join(folder_paths.get_user_directory(), "magi2_home", "files.json")


def noted():
    """[{kind, name, path}], read again when the note has changed: download.py --add works beside a running ComfyUI."""
    try:
        note = _note()
        info = os.stat(note)
        stamp = note, info.st_mtime_ns, info.st_size
        if _read[0] != stamp:
            with open(note, encoding="utf-8") as f:
                some = json.load(f)
            _read[:] = stamp, [dict(kind=x["kind"], name=x["name"], path=x["path"]) for x in some if isinstance(x, dict) and x.get("kind") in KINDS
                               and all(isinstance(x.get(key), str) and x[key] for key in ("name", "path")) and os.path.isabs(x["path"])]
        return _read[1]
    except (OSError, ValueError, TypeError, AttributeError, ImportError):          # no note yet, or not ours
        return []


def _write(some):
    note = _note()
    os.makedirs(os.path.dirname(note), exist_ok=True)
    with open(note + ".new", "w", encoding="utf-8") as f:
        json.dump(some, f, indent=1, ensure_ascii=False)
    for what in questions():
        forget(what, None)
    os.replace(note + ".new", note)
    for what in questions():
        forget(what, None)


# ---- what is there now

def _there(some):
    """{kind: {name: path}} of those that exist."""
    result = {}
    for x in some:
        if os.path.exists(x["path"]):
            result.setdefault(x["kind"], {})[x["name"]] = x["path"]
    return result


def questions(*kinds):
    """For nodes._ask(): one question for each folder, in the same form as its own ones. The separator at the end tells it from the folder's own question."""
    folders = {}
    for x in noted():
        folders.setdefault(os.path.dirname(x["path"]), []).append(x)
    return {os.path.join(folder, ""): partial(_there, some) for folder, some in folders.items() if not kinds or any(x["kind"] in kinds for x in some)}


def found(*kinds, wait=SHORT):
    """name -> path of the added files of these kinds. One whose drive has not answered yet is not among them."""
    result, some = {}, questions(*kinds)
    for answer in ask(some, wait) if some else ():
        for kind in kinds:
            for name, path in (answer or {}).get(kind, {}).items():
                result.setdefault(name, path)
    return result


def _plain(name):
    return str(name).replace("\\", "/")


def join():
    """ComfyUI's own lists get the added files, so that 'Load VAE' and every other loader shows them too. Its own files come first. Then every drive is asked, without waiting:
    a disk that sleeps is awake when the page opens."""
    import folder_paths
    names, full = folder_paths.get_filename_list, folder_paths.get_full_path
    if getattr(names, "magi2_home", False):
        return
    legacy = getattr(folder_paths, "map_legacy", lambda name: name)

    def kinds(folder):
        return [kind for kind, (_, of) in KINDS.items() if of and of == legacy(folder)] if noted() else []

    def get_filename_list(folder_name):
        listed, some = names(folder_name), kinds(folder_name)
        own = [name for name, path in found(*some).items() if path.lower().endswith(MODELS)] if some else ()       # no folders: other loaders can't open them
        return sorted({*listed, *own}) if own else listed

    def get_full_path(folder_name, filename):
        path = full(folder_name, filename)
        some = kinds(folder_name) if path is None else ()
        return next((p for name, p in found(*some).items() if _plain(name) == _plain(filename)), None) if some else path
    get_filename_list.magi2_home = True
    folder_paths.get_filename_list, folder_paths.get_full_path = get_filename_list, get_full_path
    if noted():
        ask(questions(), 0)


# ---- a new path

def tidy(text):
    """The path in what somebody typed or pasted: quotes as Windows' "Copy as path" puts them, file:// links, ~, %VARIABLES%, and backslashes before spaces from a terminal."""
    text = text.strip().strip("\u200e\u200f\u202a\u202c\ufeff").removeprefix("& ").strip()
    while len(text) > 1 and (text[0], text[-1]) in (('"', '"'), ("'", "'"), ("“", "”"), ("‘", "’"), ("`", "`"), ("«", "»")):
        text = text[1:-1].strip()
    if not text or "\0" in text:
        raise Unusable("Give the full path of a file or folder.")
    if text.lower().startswith("file:"):
        at = urlsplit(text)
        text = unquote(at.path)
        if at.netloc and at.netloc.lower() != "localhost":
            text = f"//{at.netloc}{text}"
        elif re.match(r"/[A-Za-z]:", text):
            text = text[1:]
    if re.match(r"https?://", text, re.I):
        raise Unusable("This is a link. Download the file, then give its path on this PC.")
    if os.name != "nt" and re.match(r"[A-Za-z]:[\\/]", text):
        inside = f"/mnt/{text[0].lower()}/" + _plain(text[3:])       # Windows' drives in WSL
        if not os.path.isdir(inside[:6]):
            raise Unusable(f"{text} is a path of Windows, but ComfyUI doesn't run on Windows here. Give the path as its system sees it.")
        text = inside
    path = os.path.expandvars(os.path.expanduser(text))
    if os.name == "nt" and re.fullmatch("[A-Za-z]:", path):
        path += "\\"
    if not os.path.isabs(path):
        raise Unusable(f"{text} is not a full path. A full path begins with " + ("the drive, such as D:\\models." if os.name == "nt" else "/."))
    if os.name != "nt" and "\\" in path:
        path = re.sub(r"\\(.)", r"\1", path)
    return os.path.normpath(path)


def header(path):
    """({tensor: shape}, the file's notes, bytes that it should have) of a safetensors file."""
    with open(path, "rb") as f:
        n, = struct.unpack("<Q", f.read(8))
        if n > HEADER:
            raise ValueError("not a safetensors file")
        some = json.loads(f.read(n))
    notes = some.pop("__metadata__", None) or {}
    return {key: v["shape"] for key, v in some.items()}, notes, 8 + n + max((v["data_offsets"][1] for v in some.values()), default=0)


def _kind(keys, name, notes=()):
    """What these tensors are for MAGI-2, or None. keys: {tensor: shape}, or only the names."""
    all_, name = "\n".join(keys), name.lower()
    if re.search(r"\.lora_(A|B|down|up)\b", all_):
        return "loras" if re.search(r"(linear_qkv|linear_proj|gate_up_proj|down_proj|split_linear|merge_linear|up_gate_proj|moe_mlp\.W_\w+)\.lora_", all_) else None
    if re.search(r"\.mlp\.moe_mlp\.(W_|experts\.)", all_) or "entropack_meta" in notes:
        return "experts"
    if "block.layers." in all_ and ".attention.linear_" in all_:
        return "trunk" if ".mlp.modality_" in all_ or ".mlp.shared_" in all_ else "refiner"
    if f"layers.{TEXT_LAYERS - 1}." in all_ and "embed_tokens" in all_ and ".experts." not in all_:
        return "text_encoders"
    if "decoder.conv1.weight" in keys and "encoder.conv1.weight" in keys:
        return "vae" if isinstance(keys, dict) and keys["decoder.conv1.weight"][1:2] == [48] else None            # 16 channels: Wan 2.1
    if "resizer.conv_in." in all_ or "latent" in name and re.search("upscal|resiz", name):
        return "latent_upscale_models"
    return None


def _reads(path):
    """Whether this file or folder is a Qwen3.5-27B that text.py can read."""
    from .text_formats import known
    return bool(known(path))


def _file(path):
    """(kind, path to note, "" or why it can't run yet) of one file. None if MAGI-2 has no use for it, and no kind if it is broken."""
    folder, name = os.path.split(path)
    low, above = name.lower(), os.path.basename(folder).lower()
    if low.endswith((".safetensors", ".sft")):
        try:
            keys, notes, size = header(path)
        except (ValueError, struct.error, TypeError, KeyError, AttributeError):
            return "", path, "this is not a complete safetensors file. The download probably broke off"
        kind = _kind(keys, name, notes)
        if kind == "experts" and any(".experts.codes_2bit" in key for key in keys) and not any(".experts.codes_1bit" in key for key in keys):
            first = os.path.join(folder, re.sub("2bit(_to_4bit)?", "1bit", name, flags=re.I))              # one name stands for all three files
            return ("experts", first, "") if first != path and os.path.isfile(first) else ("", path, "these weights are in several files, and the one with 1 bit is missing beside it")
        if kind == "text_encoders" and not _reads(path):
            return None
        there = os.path.getsize(path)
        return kind and (kind, path, f"it is unfinished: {there / 1e9:.1f} of {size / 1e9:.1f} GB" if there < size else "")
    if low.endswith((".pyt", ".pt", ".pth")):                        # known by name alone: they are read with weights_only when a clip needs them
        if "ear_vae" in low:
            return "sound", path, ""
        if re.search(r"wan.?2[._]2.*vae", low):
            return "vae", path, ""
        if "refiner" in low + above and "adapter" in low:
            return "loras", path, ""
    if low.endswith(".gguf") and not re.search(r"-(?!00001)\d{5}-of-\d{5}\.gguf$", low) and _reads(path):       # of several parts, the first stands for all
        return "text_encoders", path, ""
    return None


def _latentflow(folder):
    """Whether this folder holds LatentFlow's planes, which are folders of their own."""
    try:
        from .latentflow import is_latentflow
        return is_latentflow(folder)
    except (ImportError, OSError, ValueError, KeyError):
        return False


def _model(folder, names):
    """The same for a folder that is one model: the experts as our converter writes them, or parts with their index. False: a folder of single files."""
    if all(name in names for name in PLANES) or _latentflow(folder):
        return "experts", folder, ""
    if INDEX not in names:
        return False
    try:
        with open(os.path.join(folder, INDEX), encoding="utf-8") as f:
            index = json.load(f)
        parts, keys = sorted(set(index["weight_map"].values())), list(index["weight_map"])
        notes = {"entropack_meta": 1} if "entropack" in str((index.get("metadata") or {}).get("format")) else {}
    except (ValueError, KeyError, TypeError, AttributeError):
        return "", folder, f"its {INDEX} can't be read. Download it again"
    kind, lost = _kind(keys, os.path.basename(folder), notes), [name for name in parts if os.path.basename(name) not in names]
    if kind == "text_encoders" and not lost and not _reads(folder):
        kind = None
    return kind and (kind, folder, f"{len(lost)} of its {len(parts)} parts are missing, such as {lost[0]}" if lost else "")


def _some(names, most=5):
    return ", ".join(names[:most]) + (f" and {len(names) - most} more" if len(names) > most else "")


def _above(path):
    """What of a path exists, and what lies there."""
    at = path
    while not os.path.isdir(at) and os.path.dirname(at) != at:
        at = os.path.dirname(at)
    if not os.path.isdir(at):
        return f"The drive {os.path.splitdrive(path)[0] or at} is not there."
    names = sorted(name for name in os.listdir(at) if not name.startswith((".", "$")))
    gone = os.path.relpath(path, at).split(os.sep)[0]
    near = sorted(names, key=lambda name: (-len(os.path.commonprefix([name.lower(), gone.lower()])), name))        # what looks like it first
    return f"There is no {gone} in {at}. " + (f"It holds {_some(near)}." if names else "It is empty.")


def _other(path):
    """What a file is instead."""
    name = os.path.basename(path)
    if name.lower().endswith((".safetensors", ".sft")):
        keys = header(path)[0]
        lora = any(".lora_" in key or key.startswith("lora_") for key in keys)
        return f"{name} is {'a LoRA for' if lora else 'made for'} another model" + (f": its tensors have names like {next(iter(keys))}." if keys else ".")
    return f"{name} is not a file that MAGI-2 can use. Weights and LoRAs end in .safetensors, text encoders also in .gguf."


def look(path):
    """[(kind, path, "" or why it can't run yet)] of all that MAGI-2 can use there. Raises Unusable with what lies there instead."""
    try:
        if os.path.isdir(path):
            return _search(path)
        if not os.path.isfile(path):
            raise Unusable(_above(path))
        folder, name = os.path.split(path)
        if name.lower().endswith(BEGUN):
            raise Unusable(f"{name} is a download that is not finished.")
        part = re.search(r"-\d+-of-\d+\.safetensors$", name)
        if part or name.lower().endswith(".json") or name == PLANES[0]:                      # the folder is the model
            one = _model(folder, os.listdir(folder))
            if one is False:
                raise Unusable(f"{name} is one part of a model, and {INDEX} is missing beside it. Download it into the same folder." if part else
                               f"{name} doesn't name the parts of a model. The file for that is called {INDEX}.")
        else:
            one = _file(path)
        if not one:
            raise Unusable(_other(path) if not name.lower().endswith(".json") else f"The model in {folder} is made for something else than MAGI-2.")
        if not one[0]:
            raise Unusable(f"{name}: {one[2]}.")
        return [one]
    except OSError as e:
        raise Unusable(f"{path} can't be read: {e.strerror or e}.") from None


def _search(root):
    result, others, broken, seen, whole, end = [], {}, [], 0, True, time.monotonic() + PATIENCE - 5
    for at, folders, names in os.walk(root):
        one = _model(at, names)
        if one is not False:                                         # its parts are no files of their own
            folders[:], names = [], ()
            if one and one[0]:
                result.append(one)
            elif one:
                broken.append(f"{os.path.basename(at)}: {one[2]}")
            else:
                others["models in parts"] = others.get("models in parts", 0) + 1
        for name in sorted(names):
            if name.startswith(".") or not name.lower().endswith(MODELS):
                continue
            if seen >= FILES or time.monotonic() > end:
                whole = False
                break
            seen += 1
            try:
                got = _file(os.path.join(at, name))
            except OSError as e:
                got = "", "", e.strerror or str(e)
            if got and got[0]:
                result.append(got)
            elif got:
                broken.append(f"{name}: {got[2]}")
            else:
                ending = os.path.splitext(name)[1].lower()
                others[ending] = others.get(ending, 0) + 1
        if not whole:
            break
        below = 0 if at == root else len(os.path.relpath(at, root).split(os.sep))
        folders[:] = sorted(d for d in folders if below < DEPTH and not d.startswith((".", "$")) and d not in ("System Volume Information", "node_modules"))
    if not result:
        instead = ", ".join(f"{n} {kind}" for kind, n in sorted(others.items(), key=lambda x: -x[1]))
        raise Unusable(f"Nothing for MAGI-2 in {root}." + (f" Not usable: {_some(broken, 3)}." if broken else "") + (f" It holds files of other models: {instead}." if instead else "" if broken else " It holds no model files.")
                       + ("" if whole else " It is too large to search all of it: give the path of the file itself."))
    return list(dict.fromkeys(result))


def _same(a, b):
    try:
        return os.path.samefile(a, b)
    except OSError:
        return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def _name(path, taken):
    """The file's name. With its folder in front if another file has that name, or if it says nothing alone."""
    *above, name = [part for part in _plain(os.path.splitdrive(path)[1]).split("/") if part]
    taken = {_plain(n).lower() for n in taken}
    if ALIKE.fullmatch(os.path.splitext(name)[0]) and above:
        name = f"{above.pop()}/{name}"
    while name.lower() in taken and above:
        name = f"{above.pop()}/{name}"
    return name.replace("/", os.sep)


def add(text, listed=lambda kind: {}, why=lambda kind, name, path: ""):
    """Notes what one line of text leads to. listed: kind -> {name: path or None} of the lists as they are. why: what keeps the file from running, or "".
    Returns [{kind, says, name, new, problem}]."""
    path, box = tidy(text), {}

    def work():
        try:
            box["found"] = look(path)
        except Exception as e:
            box["error"] = e
    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    thread.join(PATIENCE)
    if thread.is_alive():
        raise Unusable(f"{os.path.splitdrive(path)[0] or path} doesn't answer. Is the drive connected?")
    if "error" in box:
        raise box["error"]
    result, lists = [], {}
    for kind, at, problem in box["found"]:
        have = lists[kind] = lists.get(kind) or listed(kind)
        with _lock:
            some = noted()
            old = next((x["name"] for x in some if x["kind"] == kind and _same(x["path"], at)), None) or next((n for n, p in have.items() if p and _same(p, at)), None)
            name = old or _name(at, {*have, *(x["name"] for x in some if KINDS[x["kind"]][1] == KINDS[kind][1])})
            if not old:
                _write([*some, dict(kind=kind, name=name, path=at)])
                log.info("Added to the lists: %s (%s)", name, KINDS[kind][0])
        result.append(dict(kind=kind, says=KINDS[kind][0], name=name, new=not old, problem=problem))
    for x, (_, at, _) in zip(result, box["found"]):
        problem = x["problem"] or why(x["kind"], x["name"], at)
        x["problem"] = problem[:1].upper() + problem[1:]
    return result


def remove(kind, name):
    """Only from the lists. The file stays."""
    with _lock:
        _write([x for x in noted() if (x["kind"], x["name"]) != (kind, name)])


def listing():
    """[{kind, says, name, path, state}] for the page. state: "", "gone", or "waiting" for a drive that has not answered."""
    some, result = questions(), []
    answers = dict(zip(some, ask(some, SHORT))) if some else {}
    for x in noted():
        answer = answers.get(os.path.join(os.path.dirname(x["path"]), ""))
        result.append({**x, "says": KINDS[x["kind"]][0], "state": "waiting" if answer is None else "" if x["name"] in answer.get(x["kind"], {}) else "gone"})
    return result


def routes(server, listed, why):
    """For web/anywhere.js. A path comes only from the page on this PC."""
    import asyncio
    from aiohttp import web
    from .updates import here

    def work(body):
        if not isinstance(body, dict):
            raise Unusable("The request holds no JSON object.")
        said = dict(added=[], errors=[])
        if isinstance(body.get("remove"), dict):
            remove(body["remove"].get("kind"), body["remove"].get("name"))
        for line in str(body.get("add") or "").splitlines()[:50]:    # several at once, one per line
            if line.strip():
                try:
                    said["added"] += add(line, listed, why)
                except Unusable as e:
                    said["errors"].append(str(e))
        return {**said, "files": listing()}

    @server.routes.post("/magi2_home/anywhere")
    async def anywhere(request):
        try:
            if not here(request):
                raise Unusable("Only the page on the PC that runs ComfyUI can add files from other folders. On a server: python custom_nodes/ComfyUI-MAGI2-Mamad/download.py --add PATH")
            return web.json_response(await asyncio.get_running_loop().run_in_executor(None, work, await request.json()))
        except ValueError as e:
            return web.json_response({"error": str(e)}, status=400)
        except OSError as e:
            return web.json_response({"error": f"This could not be saved: {e.strerror or e}."}, status=500)
