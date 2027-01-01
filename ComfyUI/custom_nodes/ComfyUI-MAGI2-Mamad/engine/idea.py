"""Writes a prompt for MAGI-2 from one sentence, for 'MAGI-2 Home Idea'. The file that reads the prompts, Qwen3.5-27B, can write too: ComfyUI runs it, so nothing has to be downloaded.
Or a smaller file, or a program with OpenAI's address scheme on the user's network: Ollama, LM Studio."""
import base64
import hashlib
import ipaddress
import json
import logging
import os
import re
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

log = logging.getLogger("MAGI-2 Home")
RULES = Path(__file__).absolute().parent.parent / "docs" / "prompt-assistant.txt"      # the same text that people give to an assistant
MARK = "MY IDEA:"
FIRST, REFERENCE, LOOK = "first picture", "ref_1", "only for the idea"
PICTURE = {
    FIRST: "The picture is the first picture of the clip. Name the people and things in it by what one sees, then describe what happens from there on.",
    REFERENCE: "The picture is a reference and is called ref_1.",
    LOOK: "MAGI-2 doesn't see the picture. Describe in the prompt what one has to know from it.",
}
WRITERS = re.compile(r"qwen_?3[._]?[568]|gemma_?-?4|muse_glimmer", re.I)                # files that ComfyUI can write with
LARGE = 22e9                                                                            # bytes of a card on which Qwen3.5-27B fits as a whole
ROOM = 2e9                                                                              # bytes beside the file: what it works with
LONGEST = 1024                                                                          # pixels of the longer side: enough to see what is in a picture
PORTS = ("http://127.0.0.1:11434", "http://127.0.0.1:1234")                             # Ollama, LM Studio
kept = {}                                                                               # key -> prompt, as long as ComfyUI runs


FILM = """This is a film of {n} scenes, each {s:g} seconds long. Write {n} prompts, one for each scene, all in one code block, with a line of three dashes (---) between two scenes. This replaces the rules about several scenes.
- MAGI-2 makes them one after the other and sees only one prompt at a time. So each one stands alone: say exactly how many people there are and where each one stands, and name again, in the same words, every person with age, hair and clothes, the place, the light and the look. Never write "as before". Begin with the style, without a title or label such as "Shot 1", "Scene 2" or "Style:".
- Each scene goes on in the same shot, exactly where the last one ended: the people are where they were and hold what they held.
- If a scene is in another place, or closer or wider than the last one, it begins a new shot. Then its first line is: cut: yes
- Together they tell one story: a beginning, something that changes, an end. Every scene brings something new."""


class IdeaError(RuntimeError):
    pass


class NoPrompt(IdeaError):
    """The answer holds none."""


def request(idea, seconds, pictures=0, use=FIRST, scenes=1):
    rules = RULES.read_text("utf-8").partition(MARK)[0].strip()
    facts = [FILM.format(n=scenes, s=seconds) if scenes > 1 else f"The clip is {seconds:g} seconds long.", *([PICTURE[use] if use != REFERENCE or pictures < 2 else f"The pictures are references and are called {', '.join(f'ref_{i + 1}' for i in range(pictures))}, in this order."] if pictures else [])]
    facts.append('Write running text without numbers and labels; only "Audio:" stays. If the idea names music, describe it and leave out "No music."')         # small writers forget it
    return "\n".join([rules, "", *facts, "", MARK, idea.strip()])


def key(*parts, pictures=()):
    """The same for the same idea and settings, also on another PC."""
    h = hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode())
    for picture in pictures:
        h.update(picture.mul(255).round().byte().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()[:24]


def in_workflow(png, key):
    """The prompt that an earlier run left in the workflow, for example in one that comes out of an MP4."""
    flow = (png or {}).get("workflow") or {}
    for graph in (flow, *((flow.get("definitions") or {}).get("subgraphs") or ())):
        for node in graph.get("nodes") or ():
            note = (node.get("properties") or {}).get("magi2_idea")
            if isinstance(note, dict) and note.get("key") == key and isinstance(note.get("text"), str) and note["text"].strip():
                return note["text"]


def smaller(image):
    """[1, H, W, 3] -> [1, h, w, 3] with at most LONGEST pixels on a side"""
    import torch.nn.functional as F
    image, (h, w) = image[..., :3], image.shape[1:3]
    if max(h, w) <= LONGEST:
        return image
    f = LONGEST / max(h, w)
    return F.interpolate(image.movedim(-1, 1), size=(max(1, round(h * f)), max(1, round(w * f))), mode="bicubic", antialias=True).movedim(1, -1).clamp(0, 1)


# ---- a file that ComfyUI runs

def leaf(name):
    return name.replace("\\", "/").split("/")[-1]


def choose(names, sizes, card, ours):
    """What auto takes. names: files that can write. card: its memory in bytes. ours: the text encoder of 'Text Encode'. The large one writes best but has to fit; else the largest that fits; else the smallest."""
    if ours in names and card >= LARGE:
        return ours
    fits = [n for n in names if sizes[n] + ROOM <= card]
    return max(fits, key=lambda n: (sizes[n], n)) if fits else min(names, key=lambda n: (sizes[n], n)) if names else None


def warm(path, threads=8, block=16 << 20):
    """Reads the file with several threads into the RAM that the system lends: ComfyUI reads it with one, which takes many times longer."""
    size, todo, lock = os.path.getsize(path), iter(range(0, os.path.getsize(path), block)), threading.Lock()

    def work():
        buffer = memoryview(bytearray(block))
        with open(path, "rb", buffering=0) as f:
            while True:
                with lock:
                    at = next(todo, None)
                if at is None:
                    return
                f.seek(at)
                f.readinto(buffer[:min(block, size - at)])
    with ThreadPoolExecutor(threads) as pool:
        for done in [pool.submit(work) for _ in range(threads)]:
            done.result()


def write(path, text, pictures, seed, temperature, most):
    import comfy.model_management as mm
    import comfy.sd
    import folder_paths
    from . import give_back
    size = os.path.getsize(path)
    cpu, start = mm.torch.device("cpu"), time.monotonic()
    if mm.get_free_memory(cpu) < size + 3e9:                                             # what we keep for the next clip
        give_back.give_back()
    if mm.get_free_memory(cpu) > size + 3e9:
        warm(path)
    warmed = loaded = time.monotonic()
    clip = comfy.sd.load_clip(ckpt_paths=[path], embedding_directory=folder_paths.get_folder_paths("embeddings"))
    try:
        if not callable(getattr(clip.cond_stage_model, "generate", None)):
            raise IdeaError(f"{leaf(path)} can read but not write. Choose another writer, or auto.")
        tokens = clip.tokenize(text, images=pictures, min_length=1, thinking=False)
        loaded = time.monotonic()
        return clip.decode(clip.generate(tokens, do_sample=temperature > 0, max_length=most, temperature=temperature or 1., top_k=20, top_p=.8, seed=seed))
    finally:                                                                             # the clip needs all of the card
        written = time.monotonic()
        mm.unload_model_and_clones(clip.patcher)
        del clip
        mm.cleanup_models_gc()
        mm.cleanup_models()
        mm.soft_empty_cache()
        log.info("Idea: %.1f s to read the file, %.1f s to load, to the last word %.1f s, %.1f s to leave the card.", warmed - start, loaded - warmed, written - loaded, time.monotonic() - written)


# ---- Ollama, LM Studio

class _Stay(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):                                                   # no program at home sends one elsewhere
        return None


_open = urllib.request.build_opener(urllib.request.ProxyHandler({}), _Stay).open


def home(address):
    """The address without /v1. Only one of this PC or its network: a workflow from the internet must not send your ideas elsewhere."""
    address = address.strip().rstrip("/")
    address = re.sub(r"/v1(/.*)?$", "", address if "://" in address else "http://" + address)
    parts = urllib.parse.urlsplit(address)
    try:
        found = {ipaddress.ip_address(a[4][0].split("%")[0]) for a in socket.getaddrinfo(parts.hostname, parts.port or 80)} if parts.scheme in ("http", "https") and parts.hostname else set()
    except (OSError, ValueError):
        raise IdeaError(f"{address} was not found. Check the address, and start the program there.") from None
    if not found or not all(ip.is_loopback or ip.is_private for ip in found):
        raise IdeaError(f"{address} is not in your own network. Use Ollama or LM Studio on this PC or at home.")
    return address


def _call(url, body=None, wait=5):
    with _open(urllib.request.Request(url, None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=wait) as answer:
        return json.loads(answer.read() or b"null")


def _apart(work, stop):
    """Runs work in a thread, so that × ends the waiting."""
    result = {}

    def run():
        try:
            result["is"] = work()
        except Exception as e:
            result["error"] = e
    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    while thread.is_alive():
        thread.join(.2)
        stop()
    if "error" in result:
        raise result["error"]
    return result["is"]


def _jpeg(picture):
    import io
    from PIL import Image
    out = io.BytesIO()
    Image.fromarray(picture[0].mul(255).round().byte().cpu().numpy()).save(out, "JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(out.getvalue()).decode()


def ask(address, model, text, pictures, seed, temperature, most, stop=lambda: None):
    """The answer of Ollama or LM Studio. Afterwards the model goes off the card."""
    base, names = None, []
    for one in [home(address)] if address.strip() else PORTS:
        try:
            names = [m["id"] for m in _call(one + "/v1/models").get("data") or ()]
            base = one
            break
        except (OSError, ValueError, AttributeError, KeyError, TypeError):
            continue
    if base is None:
        raise IdeaError(f"Nothing answers at {address.strip() or ' or '.join(PORTS)}. Start Ollama, or the server in LM Studio.")
    model = model.strip() or next((n for n in names if "embed" not in n.lower()), "")
    if not model:
        raise IdeaError(f"{base} has no model yet. Load one there.")
    content = [{"type": "text", "text": text}, *({"type": "image_url", "image_url": {"url": _jpeg(p)}} for p in pictures)] if pictures else text
    body = dict(model=model, messages=[dict(role="user", content=content)], seed=seed % 2 ** 31, temperature=temperature, max_tokens=max(most, 8192), stream=False)
    try:
        answer = _apart(lambda: _call(base + "/v1/chat/completions", body, 1800), stop)
        words = answer["choices"][0]["message"]["content"] or ""
    except urllib.error.HTTPError as e:
        raise IdeaError(f"{model} at {base} can't write. Write another model into 'model_name', or set 'writer' to auto. It says: error {e.code}, {e.read().decode(errors='replace')[:300]}") from None
    except (OSError, ValueError, KeyError, IndexError, TypeError) as e:
        raise IdeaError(f"{model} at {base} gave no answer. Look into the program's window, or set 'writer' to auto. Reason: {e!r}") from None
    finally:
        for path, what in (("/api/generate", dict(model=model, keep_alive=0)), ("/api/v1/models/unload", dict(instance_id=model))):      # Ollama's way, LM Studio's way
            try:
                _call(base + path, what)
                break
            except (OSError, ValueError):
                pass
    return words


TITLE = re.compile(r"""\s*(?:\#+\s*\**scene\ \d+\b[^\n]*(?:\n|$)                          # "### Scene 2 - Night"
                        |\*+\s*scene\ \d+\b[^\n*]{0,80}\*+[ \t]*:?[ \t]*(?:\n|$)               # "**Scene 1: The harbour**"
                        |\*+\s*(?:scene|shot)\ \d+\b[^\n\w]{0,4}\*+[ \t]*:?[ \t]*                        # "**Scene 1:** A man walks": the text stays
                        |(?:scene|shot)\ \d+[ \t]*(?:(?::|\.(?!\d))[ \t]*|[^\n\w]{0,3}(?:\n|$)))""", re.I | re.X)  # "Scene 1: A man walks", "Shot 1. A man walks", "Scene 1"
CUT = re.compile(r"(?mi)^[ \t*`]*cut[ \t]*[:=][ \t]*yes[ \t*`]*(?:\n|\Z)")


def untitled(text):
    if TITLE.match(text) and not (re.match(r"(?i)[\s*]*shot", text) and len(re.findall(r"(?i)\bshot \d", text)) > 1):       # a scene of several shots keeps their numbers
        text = TITLE.sub("", text, count=1)
    return text.strip()


def scene(text):
    """One scene of a film without its title. 'cut: yes' stands in front, where 'Scenes' looks for it."""
    text, cuts = CUT.subn("", untitled(text))
    text = running(text)
    return ("cut: yes\n" if cuts and text.strip() else "") + text.strip()


LABEL = re.compile(r"""(?m)(^|(?<=[.!?"\u201d]\ ))\**(?:Style\ and\ picture|Style|Scene|Actions(?:,\ one\ after\ the\ other)?|Speech(?:,\ at\ the\ moment\ when\ it\ is\ said)?|Camera)\**:\**[ \t]*(\S)""", re.X)


def running(text):
    """The list of our rules that some writers copy becomes running text: without its numbers and labels. 'Audio:' belongs to the prompt."""
    lines = text.split("\n")
    if sum(bool(re.match(r"\s*\d+[.)]\s", line)) for line in lines) >= 4:
        text = "\n".join(re.sub(r"^\s*\d+[.)]\s+", "", line) for line in lines)
    bare = "\n".join(re.sub(r"^\s*(?:\d+[.)]|[-*\u2022])\s+", "", line) for line in lines)       # a shorter list, or one with dashes: only with our labels
    if len(LABEL.findall(bare)) >= 3:
        text = re.sub(r"(?m)^\*+Audio\**:\**", "Audio:", LABEL.sub(lambda m: m[1] + m[2].upper(), bare))
    return re.sub(r"""(?m)^["\u201c](Audio:|No music\.|Nobody speaks\.)["\u201d]""", r"\1", text)


def finished(answer, scenes=1, seconds=5.):
    """The prompt out of the answer: without what the model thought and without what stands around it. Of a film, the text for 'MAGI-2 Home Scenes'."""
    from .. import prompt_node
    answer = re.sub(r"^.*</think>", "", answer, flags=re.S).strip()
    if scenes > 1:
        blocks = re.findall(r"```[^\n`]*\n(.*?)(?:```|\Z)", answer, re.S)                # some put every scene into a block of its own
        parts = [p for block in blocks or [answer] for p in re.split(r"(?m)^[ \t]*-{3,}[ \t]*$", block)]
        parts = [p for p in (scene(prompt_node.from_answer(p)) for p in parts) if p]
        if parts and len(parts) != scenes:
            log.warning("Idea: the writer made %d of %d scenes. Another seed gives another film.", len(parts), scenes)
        text = "\n\n---\n\n".join(f"seconds: {seconds:g}\n{p}" for p in parts)
    else:
        text = running(untitled(prompt_node.from_answer(answer)))
    if not text.strip():
        raise NoPrompt("The writer gave no prompt, twice. Try another writer.")
    return text
