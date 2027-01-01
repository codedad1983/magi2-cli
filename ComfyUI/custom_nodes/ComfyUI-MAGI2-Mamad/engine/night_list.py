"""'Night List': reads the list, puts each row into the workflow, and remembers what is done. Plain Python: no torch, no ComfyUI."""
import csv
import io
import json
import os
import re
import time
import zlib

KIND = "MAGI2HomeNightList"
MOST = 1000                                                          # rows
WAITING, RUNNING, DONE, FAILED, LEFT = "waiting", "running", "done", "failed", "left out"
NAMES_KIND, NAMER = "MAGI2HomeNightNames", "990"                      # the node that names the clips of a shared Run
NOT_SHARED = "MAGI2HomeRunTogether", "MAGI2HomeVariation"
TRIES = 2                                                            # a row during which ComfyUI ended this often has failed

WORDS, SEED, SECONDS, SIZE, WIDTH, HEIGHT, PICTURE, VIDEO, SOUND, NAME = "words", "seed", "seconds", "size", "width", "height", "picture", "video", "sound", "name"
NAMES = {                                                            # what people write above their columns
    WORDS: "words prompt text description what caption", SEED: "seed noise_seed", SECONDS: "seconds second sec s length duration", SIZE: "size resolution",
    WIDTH: "width", HEIGHT: "height", PICTURE: "picture image photo first_picture first_frame first_image", VIDEO: "video", SOUND: "sound audio voice", NAME: "name file filename file_name title",
}
KNOWN = {word: column for column, words in NAMES.items() for word in words.split()}
FILES = {PICTURE: (("LoadImage", "image"),), VIDEO: (("LoadVideo", "file"), ("VHS_LoadVideo", "video")), SOUND: (("LoadAudio", "audio"),)}
TEXTS = {"MAGI2HomeTextEncode": "prompt", "MAGI2HomeScenes": "scenes", "MAGI2HomePrompt": "from_assistant", "CLIPTextEncode": "text"}      # the first class that the workflow has
PLAIN = "value", "text", "string", "prompt", "from_assistant", "seed", "int", "float", "number"                                                     # the input of a node that only holds a value


class Wrong(ValueError):
    """What the user has to change."""


# ---- the list

def column(head):
    """'First picture' -> picture, 'Picture 2' -> picture 2. Others stay as they are: they may be a setting of the workflow."""
    plain = re.sub(r"[\s_-]+", "_", str(head).strip().strip("*_").lower())
    number = re.fullmatch(r"([a-z_]+?)_?(\d)", plain)
    if number and KNOWN.get(number[1]) in FILES:
        return KNOWN[number[1]] + (f" {number[2]}" if number[2] != "1" else "")
    return KNOWN.get(plain, str(head).strip().strip("*"))


def _table(rows, known=lambda head: False):
    """Rows with their names above. None: the first row names nothing that we know."""
    rows = [[cell.strip() for cell in row] for row in rows if any(cell.strip() for cell in row)]
    if not rows:
        return None
    heads = [column(cell) for cell in rows[0]]
    if WORDS not in heads and not (len(heads) > 1 and sum(h.split(" ")[0] in NAMES or bool(h) and known(h) for h in heads) * 2 > len(heads)):
        return None
    return [{head: cell for head, cell in zip(heads, row) if head and cell} for row in rows[1:]]


def _guess(rows):
    """Columns without names: the longest text is the prompt, and a size or a file is known by its look."""
    wide = max(map(len, rows))
    rows = [[cell.strip() for cell in row] + [""] * (wide - len(row)) for row in rows]
    columns = list(zip(*rows))
    words = max(range(wide), key=lambda i: sum(map(len, columns[i])))
    heads, unclear = [], []
    for i, cells in enumerate(columns):
        cells = [c for c in cells if c]
        every = lambda pattern: cells and all(re.fullmatch(pattern, c, re.I) for c in cells)
        kind = (WORDS if i == words else SIZE if every(r"\d+\s*[x×*]\s*\d+|\d+p") else PICTURE if every(r".+\.(png|jpe?g|webp|bmp)") else SOUND if every(r".+\.(wav|mp3|flac|ogg|m4a)")
                else VIDEO if every(r".+\.(mp4|mov|webm|mkv)") else SECONDS if every(r"\d+(\.\d+)?\s*(s|sec|seconds)") else None)
        if kind is None and cells:
            if every(r"[\d.,]+") or NAME in heads:
                unclear.append(i + 1)
            else:
                kind = NAME
        heads.append(kind if kind not in heads else None)
    return [{h: c for h, c in zip(heads, row) if h and c} for row in rows], [f"Column {i} has no name, so it is not used. Write the names into the first line, such as: prompt, seed, seconds." for i in unclear]


def _bare(line):
    """Without the bullet or the quotation marks around it"""
    line = re.sub(r"^\s*[-*•]\s+", "", line).strip()
    return line[1:-1].strip() if len(line) > 2 and (line[0], line[-1]) in (('"', '"'), ("“", "”"), ("«", "»")) and line[0] not in line[1:-1] else line


def _json(text):
    try:
        found = json.loads(text)
    except ValueError:
        return None
    if isinstance(found, dict):
        found = next((v for v in found.values() if isinstance(v, list)), None)
    if not isinstance(found, list) or not all(isinstance(x, (str, dict)) for x in found):
        return None
    cell = lambda v: "" if v is None else v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
    return [{WORDS: x} if isinstance(x, str) else {column(k): cell(v) for k, v in x.items() if cell(v)} for x in found]


def read(text, known=lambda head: False):
    """known(head): whether this is the name of a setting of the workflow. Returns ([{column: text}], [what to say about it]). One prompt per line; a line --- between prompts of several lines; a table from a spreadsheet, a CSV file or a chat; JSON."""
    text, notes = str(text or "").replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff").strip(), []
    if not text:
        return [], []
    rows = _json(text) if text[0] in "[{" else None
    first = text.split("\n", 1)[0]
    if rows is None and first.count("|") > 1 and re.search(r"^\s*\|?\s*:?-{2,}[\s:|-]*$", text, re.M):                                   # a table as chats write it
        rows = _table([line.strip().strip("|").split("|") for line in text.split("\n") if "|" in line and not re.fullmatch(r"[\s:|-]+", line)], known)
    if rows is None:
        for mark in "\t;,":
            if mark not in first:
                continue
            try:
                cells = [r for r in csv.reader(io.StringIO(text), delimiter=mark) if any(c.strip() for c in r)]
            except csv.Error:
                continue
            rows = _table(cells, known)
            if rows is None and mark == "\t" and len({len(r) for r in cells}) == 1:
                rows, notes = _guess(cells)
            if rows is not None:
                break
    if rows is None:
        cut = re.split(r"^[ \t]*-{3,}[ \t]*$", text, flags=re.M)
        if len(cut) > 1:
            parts = [p.strip() for p in cut]
        else:
            parts = [line.strip() for line in text.split("\n") if line.strip()]
            if len(parts) > 1 and column(parts[0]) == WORDS:         # one column of a spreadsheet with its name
                parts = parts[1:]
            counted = [re.match(r"(\d+)[.)]\s+", p) for p in parts]
            if len(parts) > 1 and all(counted) and [int(m[1]) for m in counted] == list(range(int(counted[0][1]), int(counted[0][1]) + len(parts))):
                parts = [p[m.end():] for p, m in zip(parts, counted)]
            parts = [_bare(p) for p in parts]
        rows = [{WORDS: p} for p in parts]
    rows = [r for r in ({k: v for k, v in r.items() if v} for r in rows) if r]
    if len(rows) > MOST:
        raise Wrong(f"The list has {len(rows)} rows. It takes {MOST}.")
    return rows, notes


# ---- the workflow

def linked(value):
    return isinstance(value, (list, tuple)) and len(value) == 2 and isinstance(value[1], int) and not isinstance(value[0], (list, dict))


def clean(graph):
    """The workflow as ComfyUI gets it, without 'Night List'"""
    return {str(k): {**n, "inputs": dict(n.get("inputs") or {})} for k, n in (graph or {}).items() if isinstance(n, dict) and n.get("class_type") and n["class_type"] != KIND}


def order(at):
    return [int(x) if x.isdigit() else 0 for x in str(at).split(":")]


def title(graph, at):
    n = graph[at]
    return n.get("title") or (n.get("_meta") or {}).get("title") or n["class_type"]


def saves(graph):
    """The nodes that write a file and take a name for it"""
    return sorted((k for k, n in graph.items() if isinstance(n["inputs"].get("filename_prefix"), str) and "Latent" not in n["class_type"]), key=order)


def before(graph, ends):
    """These nodes and all that lead to them, the nearest first. What only leads to a negative prompt is left out."""
    seen = {str(k): None for k in ends}
    ways = list(seen)
    for at in ways:
        for name, value in graph[at]["inputs"].items():
            if linked(value) and name != "negative" and str(value[0]) in graph and str(value[0]) not in seen:
                seen[str(value[0])] = None
                ways.append(str(value[0]))
    return ways


def source(graph, at, name):
    """Where the value of this input is written: here, or in the node that is connected to it. None: it is calculated."""
    for _ in range(20):
        value = graph[at]["inputs"].get(name)
        if not linked(value):
            return (at, name) if name in graph[at]["inputs"] else None
        at = str(value[0])
        if at not in graph:
            return None
        name = next((n for n in PLAIN if n in graph[at]["inputs"]), None)
        if name is None:
            return None
    return None


def places(graph):
    """column -> [(node, input)] for the columns that this workflow can take"""
    on = before(graph, saves(graph) or graph)
    find = lambda kinds, name: list(dict.fromkeys(filter(None, (source(graph, k, name) for k in on if graph[k]["class_type"] in kinds and name in graph[k]["inputs"]))))
    out = {}
    for kind, name in TEXTS.items():
        found = find([kind], name)
        if found:
            out[WORDS] = found
            break
    helper = "MAGI2HomeIdea", "MAGI2HomeRefiner", "MAGI2HomeJoinClips", "MAGI2HomeCompareClips"
    ours = lambda name: [p for k in on if graph[k]["class_type"].startswith("MAGI2Home") and graph[k]["class_type"] not in helper and name in graph[k]["inputs"] for p in [source(graph, k, name)] if p]
    seeds = [p for k in on if graph[k]["class_type"] not in helper for name in ("seed", "noise_seed", "first_seed") if name in graph[k]["inputs"] for p in [source(graph, k, name)] if p]
    noisy = [p for p in seeds if graph[p[0]]["inputs"].get("add_noise") != "disable"]
    out[SEED] = sorted(dict.fromkeys(seeds), key=lambda p: (p not in noisy, order(p[0])))
    for name in SECONDS, WIDTH, HEIGHT:
        out[name] = list(dict.fromkeys(ours(name)))
    for k in on:                                                     # the writer of the prompt has to know the length too
        if graph[k]["class_type"] == "MAGI2HomeIdea" and out[SECONDS] and graph[k]["inputs"].get("seconds") == graph[out[SECONDS][0][0]]["inputs"][out[SECONDS][0][1]]:
            out[SECONDS].append((k, "seconds"))
    for name, kinds in FILES.items():
        found = sorted((p for kind, field in kinds for p in find([kind], field)), key=lambda p: order(p[0]))
        for i, p in enumerate(found):
            out[name + (f" {i + 1}" if i else "")] = [p]
    return {k: v for k, v in out.items() if v}


def setting(graph, head):
    """A column named after a setting: 'steps', or 'Load LoRA.strength_model' if several nodes have it. [] if there is none."""
    node, dot, name = head.rpartition(".")
    same = lambda a, b: re.sub(r"[\s_-]+", "_", a.strip().lower()) == re.sub(r"[\s_-]+", "_", b.strip().lower())
    found = [(k, i) for k in sorted(graph, key=order) for i in graph[k]["inputs"] if same(i, name) and (not dot or same(title(graph, k), node) or k == node.strip()) and not i.startswith("filename_prefix")]
    found = list(dict.fromkeys(filter(None, (source(graph, *p) for p in found))))
    if len(found) > 1 and len({json.dumps(graph[k]["inputs"][i]) for k, i in found}) > 1:
        raise Wrong(f"Several nodes have a setting '{name}'. Write the node's title before it: {title(graph, found[0][0])}.{found[0][1]}")
    return found


def has(graph, head):
    try:
        return bool(setting(graph, head))
    except Wrong:                                                    # several nodes have it
        return True


def number(text, name, whole=False):
    text = str(text).strip().replace("\u202f", "").replace("\xa0", "")
    clock = re.fullmatch(r"(\d+):(\d\d)", text)
    if name == SECONDS and clock:
        return int(clock[1]) * 60 + int(clock[2])
    text = re.sub(r"\s*(s|sec|seconds|px)$", "", text, flags=re.I)
    if re.fullmatch(r"-?\d+,\d{1,2}", text):                         # 7,5
        text = text.replace(",", ".")
    if re.fullmatch(r"-?\d+", text):
        return int(text)                                             # large seeds lose digits as floats
    try:
        value = float(text)
        if value != value or abs(value) == float("inf") or whole and not value.is_integer():
            raise ValueError
    except ValueError:
        raise Wrong(f"{name}: '{text}' is not a {'whole ' if whole else ''}number.") from None
    return int(value) if value.is_integer() else value


def size(text, wide=True):
    """'1280x720', '1280 × 720' or '720p', which keeps the way the workflow's own clip stands"""
    m = re.fullmatch(r"\s*(\d+)\s*(?:px)?\s*[x×*:/]\s*(\d+)\s*(?:px)?\s*", str(text), re.I)
    if m and min(int(m[1]), int(m[2])) >= 64:
        return int(m[1]), int(m[2])
    m = re.fullmatch(r"\s*(\d{3,4})p\s*", str(text), re.I)
    if m:
        low = int(m[1])
        high = round(low * 16 / 9 / 16) * 16
        return (high, low) if wide else (low, high)
    raise Wrong(f"size: '{text}' is not a size. Write 1280x720.")


def convert(text, old, name, choose=None):
    """The cell as the kind of value that stands in this setting now. choose(text): the choice of a menu that is meant, None if it is no menu."""
    text = str(text).strip()
    if isinstance(old, bool):
        if text.lower() in ("on", "yes", "true", "1", "x"):
            return True
        if text.lower() in ("off", "no", "false", "0"):
            return False
        raise Wrong(f"{name}: '{text}' is neither on nor off.")
    if isinstance(old, (int, float)):
        return number(text, name, isinstance(old, int) and name.endswith("seed"))
    return (choose and choose(text)) or text


def named(text, files):
    """The file of ComfyUI's input folder that is meant: 'fox.png', 'fox', or the whole path from another place."""
    asked = str(text).strip().strip('"').replace("\\", "/")
    leaf = asked.split("/")[-1]
    for same in (lambda f: f == asked, lambda f: f.split("/")[-1] == leaf, lambda f: f.split("/")[-1].lower() == leaf.lower(), lambda f: os.path.splitext(f.split("/")[-1])[0].lower() == leaf.lower()):
        found = [f for f in files if same(f)]
        if found:
            return found[0]
    raise Wrong(f"'{leaf}' is not in ComfyUI's input folder. Drop the file onto this node.")


def label(row, i, count):
    """'007 fox': the number in the list and the name, or else the first words"""
    text = row.get(NAME) or row.get(WORDS) or ""
    if row.get(NAME):
        text = re.sub(r"\.(mp4|mov|webm|mkv)$", "", text, flags=re.I)
    text = re.sub(r"\s+", " ", re.sub(r'[\\/:*?"<>|%\x00-\x1f]+', " ", text)).strip(" .")
    if not row.get(NAME) and len(text) > 40:
        text = text[:41].rsplit(" ", 1)[0]
    text = text.encode("utf-8", "ignore")[:120].decode("utf-8", "ignore").strip(" .,;")
    return f"{i:0{max(3, len(str(count)))}d}" + (f" {text}" if text else "")


def sign(text):
    """A short sign for a list, so that the page knows whether it has been started"""
    return f"{zlib.crc32(str(text or '').strip().encode('utf-8', 'replace')):08x}"


def folder(name):
    text = re.sub(r"\s+", " ", re.sub(r'[\\/:*?"<>|%\x00-\x1f]+', " ", str(name or ""))).strip(" .")
    return text.encode("utf-8", "ignore")[:80].decode("utf-8", "ignore").strip(" .") or "Night list"


def plan(graph, rows, files=None, choose=None):
    """What every row changes: [{"set": [(node, input, value)], "wrong": None or why}], [notes]. files(column) -> the names in the input folder. choose(class, input, text) -> a choice of a menu."""
    can, own, notes, unused, out = places(graph), {}, [], [], []
    for head in dict.fromkeys(h for row in rows for h in row):
        if head in can or head in (NAME, SIZE):
            continue
        try:
            found = setting(graph, head)
        except Wrong as e:
            raise Wrong(str(e)) from None
        if found:
            own[head] = found
        elif head == WORDS and any(n["class_type"] == "MAGI2HomeTextEncodeSeveral" for n in graph.values()):
            raise Wrong("'Text Encode (Several Prompts)' already holds several clips. Use 'MAGI-2 Home Text Encode' in its place: the list brings the prompts.")
        elif head.split(" ")[0] in NAMES:
            what = {PICTURE: "'Load Image'", VIDEO: "'Load Video'", SOUND: "'Load Audio'", WORDS: "text for a prompt"}.get(head.split(" ")[0], f"setting '{head}'")
            raise Wrong(f"The list has a column '{head}', but this workflow has no {what} for it.")
        else:
            unused.append(head)
    if unused:
        notes.append(f"Not a setting of this workflow, so not used: {', '.join(unused)}.")
    if len(can.get(WORDS, ())) > 1 and any(row.get(WORDS) for row in rows):
        first = can[WORDS][0]
        raise Wrong(f"This workflow has {len(can[WORDS])} prompts. Name the column after the one that you mean, such as '{title(graph, first[0])}.{first[1]}'.")
    if not saves(graph):
        raise Wrong("Connect a node that saves the clip, such as 'Save Video'.")
    if any(row.get(SIZE) for row in rows) and not (can.get(WIDTH) and can.get(HEIGHT)):
        raise Wrong("The list has a column 'size', but this workflow has no width and height.")
    value = lambda place: graph[place[0]]["inputs"][place[1]]
    seeds, again = can.get(SEED, []), {}
    for row in rows:
        change, wrong = {}, None
        try:
            if can.get(WORDS) and not row.get(WORDS) and not any(k in row for k in own):
                if not str(value(can[WORDS][0])).strip():
                    raise Wrong("This row has no prompt.")
            for head, text in row.items():
                if head in own:
                    for at, name in own[head]:
                        if graph[at]["class_type"] == "MAGI2HomeIdea" and name == "idea" and WORDS not in row:
                            change[at, "prompt"] = ""                # empty: it writes a new one from the idea
                        change[at, name] = convert(text, graph[at]["inputs"][name], name, choose and (lambda t, at=at, name=name: choose(graph[at]["class_type"], name, t)))
                elif head == WORDS:
                    change[can[WORDS][0]] = text
                elif head in (SECONDS, WIDTH, HEIGHT):
                    for p in can[head]:
                        change[p] = number(text, head, head != SECONDS)
                elif head == SIZE:
                    w, h = size(text, value(can[WIDTH][0]) >= value(can[HEIGHT][0]))
                    change.update({p: w for p in can[WIDTH]} | {p: h for p in can[HEIGHT]})
                elif head.split(" ")[0] in FILES:
                    change[can[head][0]] = named(text, files(head.split(" ")[0])) if files else text
            same = json.dumps(sorted((k, str(v)) for k, v in row.items() if k != NAME))
            if seeds and SEED not in row and again.get(same):        # the same row twice: another clip
                change.update({p: (value(p) + again[same]) % 2 ** 64 for p in seeds})
            elif seeds and SEED in row:                              # several samplers of one clip keep their distance
                seed = number(row[SEED], SEED, True)
                if seed < 0:
                    raise Wrong(f"seed: {seed} is below 0.")
                change.update({p: (value(p) - value(seeds[0]) + seed) % 2 ** 64 for p in seeds})
            again[same] = again.get(same, 0) + 1
        except Wrong as e:
            wrong = str(e)
        out.append({"set": [[at, name, v] for (at, name), v in change.items()], "wrong": wrong})
    return out, notes


def filled(graph, change, prefix):
    """A copy of the workflow with the values of one row and its file name"""
    new = {k: {**n, "inputs": dict(n["inputs"])} for k, n in graph.items()}
    for at, name, value in change:
        new[at]["inputs"][name] = value
    for i, at in enumerate(saves(new)):
        own = prefix if new[at]["class_type"] != "MAGI2HomeSaveClip" else prefix.replace("/", " ")
        new[at]["inputs"]["filename_prefix"] = own + (f" {chr(98 + i - 1)}" if i else "")
    return new


def names_for(names, count):
    """The names of the clips of a shared Run. If somebody stopped one of them, nobody knows here which: then they are only numbered."""
    if len(names) == count:
        return names
    first, last = (re.search(r"\d{3,}", os.path.basename(n)) for n in (names[0], names[-1]))
    begin = names[0][:len(names[0]) - len(os.path.basename(names[0])) + first.start()]
    return [f"{begin}{first[0]}-{last[0]} clip {i}" for i in range(1, count + 1)]


def shared(graph, changes, names, folder):
    """One Run for several rows that differ only in their prompt. None: this workflow can't."""
    found = places(graph).get(WORDS) or []
    if len(found) != 1 or not 1 < len(changes) <= 32:
        return None
    at, name = found[0]
    encoder = graph[at]
    wires = [v for n in graph.values() for v in n["inputs"].values() if linked(v)]
    if not all(any(map(linked, graph[k]["inputs"].values())) for k in saves(graph)) or (encoder["class_type"], name) != ("MAGI2HomeTextEncode", "prompt") or any(str(v[0]) == at and v[1] for v in wires) or any(n["class_type"] in NOT_SHARED or n["inputs"].get("batch_size", 1) != 1 for n in graph.values()):
        return None
    prompts = [next((v for k, i, v in c if (k, i) == (at, name)), encoder["inputs"][name]) for c in changes]
    new = filled(graph, [c for c in changes[0] if (c[0], c[1]) != (at, name)], "")
    new[at] = {**encoder, "class_type": "MAGI2HomeTextEncodeSeveral", "inputs": {**{k: v for k, v in encoder["inputs"].items() if k in ("text_encoder", "references")}, "prompts": str(len(prompts)), **{f"prompts.prompt_{i}": w for i, w in enumerate(prompts, 1)}}}
    single = [filled(graph, [], f"{folder}/{n}") for n in names]
    for i, k in enumerate(saves(graph)):                             # every clip gets the file name that it would have alone
        new[f"{NAMER}{i}"] = {"class_type": NAMES_KIND, "inputs": {"names": "\n".join(one[k]["inputs"]["filename_prefix"] for one in single), "clips": next(v for v in graph[k]["inputs"].values() if linked(v))}}
        new[k]["inputs"]["filename_prefix"] = [f"{NAMER}{i}", 0]
    return new


def alike(graph, change):
    """The same text for rows that can share a Run: all but the prompt is the same."""
    at = [tuple(p) for p in places(graph).get(WORDS, ())]
    return json.dumps(sorted([k, i, str(v)] for k, i, v in change if (k, i) not in at))


def page(workflow, where, change):
    """The workflow for the MP4, with this row's values, so that the file opens as it was made. None if one of them has no place: ComfyUI then opens the values themselves.
    where: {"node|input": [node of the workflow, place in its widgets_values]} from the page."""
    if not isinstance(workflow, dict):
        return None
    new = json.loads(json.dumps(workflow))
    nodes = {str(n.get("id")): n for n in new.get("nodes") or []}
    for at, name, value in change:
        at, i = (where or {}).get(f"{at}|{name}") or (at, None)
        node = nodes.get(str(at))
        values = (node or {}).get("widgets_values")
        if isinstance(values, dict) and name in values:
            values[name] = value
        elif isinstance(values, list) and isinstance(i, int) and 0 <= i < len(values):
            values[i] = value
        else:
            return None
    new["nodes"] = [n for n in new["nodes"] if n.get("type") != KIND]
    return new


def bytes_of(width, height, fps, seconds):
    """About the size of an MP4 as 'Save Video' writes it: our own clips have 0.17 to 0.75 bits per pixel."""
    return (width * height * fps * .4 + 200e3) * seconds / 8


# ---- what is done

class Night:
    """The list that runs: kept in one file, so that it goes on after a restart. Only the server's thread and the page's requests touch it, one at a time."""

    def __init__(self, path):
        self.path, self.state = path, None
        try:
            with open(path, encoding="utf-8") as f:
                state = json.load(f)
            if isinstance(state.get("rows"), list) and isinstance(state.get("jobs"), list):
                self.state = state
        except (OSError, ValueError, AttributeError):
            pass

    def keep(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path + ".new", "w", encoding="utf-8") as f:
            json.dump(self.state, f, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(self.path + ".new", self.path)

    @property
    def rows(self):
        return self.state["rows"] if self.state else []

    def open(self):
        return any(r["state"] in (WAITING, RUNNING) for r in self.rows)

    def start(self, name, graph, workflow, where, rows, changes, seconds, sign=None, together=1):
        """A new list. While another one is running, its rows come after that one's."""
        name = folder(name)
        if not self.open():
            self.state = {"jobs": [], "rows": [], "paused": False, "why": None}
        self.state["paused"], self.state["why"] = False, None
        self.state["jobs"].append({"name": name, "graph": graph, "workflow": workflow, "where": where, "sign": sign, "together": together})
        for i, (row, change, s) in enumerate(zip(rows, changes, seconds), 1):
            self.rows.append({"job": len(self.state["jobs"]) - 1, "name": label(row, i, len(rows)), "set": change["set"], "state": FAILED if change["wrong"] else WAITING, "error": change["wrong"],
                              "expected": s, "files": [], "tries": 0, "wrong": bool(change["wrong"]), "alone": False, "id": None, "since": None, "took": None, "ended": None})
        self.keep()

    def running(self):
        """The rows of the Run that is going on: one, or those that share it"""
        return [r for r in self.rows if r["state"] == RUNNING]

    def next(self):
        """The rows of the next Run, [] if there is none"""
        waiting = [r for r in self.rows if r["state"] == WAITING] if self.state and not self.state["paused"] else []
        if not waiting:
            return []
        first, job = waiting[0], self.state["jobs"][waiting[0]["job"]]
        most = job.get("together") or 1
        if most < 2 or first.get("alone"):
            return [first]
        key = alike(job["graph"], first["set"])
        some = [r for r in waiting if r["job"] == first["job"] and not r.get("alone") and alike(job["graph"], r["set"]) == key][:most]
        return some if self._shared(some) else [first]

    def _shared(self, rows):
        job = self.state["jobs"][rows[0]["job"]]
        return shared(job["graph"], [r["set"] for r in rows], [r["name"] for r in rows], job["name"])

    def prompt(self, rows):
        """(the workflow for ComfyUI, the one for the file)"""
        if len(rows) > 1:
            return self._shared(rows), None
        job, row = self.state["jobs"][rows[0]["job"]], rows[0]
        return filled(job["graph"], row["set"], f"{job['name']}/{row['name']}"), page(job["workflow"], job["where"], row["set"])

    def begin(self, rows, key):
        for row in rows:
            row.update(state=RUNNING, id=key, since=None, begun=time.time(), tries=row["tries"] + 1, error=None)
        self.keep()

    def finish(self, rows, files, error=None, took=None):
        """The end of a Run. Each clip belongs to the row whose name it has. What a shared Run did not make is made alone."""
        name = lambda row: (row["name"] + "_", row["name"] + " b_", f"{self.state['jobs'][row['job']]['name']} {row['name']}_", f"{self.state['jobs'][row['job']]['name']} {row['name']} b_")
        many = len(rows) > 1
        fewer = many and files and not error and not any(f["filename"].startswith(name(row)) for f in files for row in rows)                                 # one was stopped by hand: see names_for()
        for row in rows:
            own = [f for f in files if f["filename"].startswith(name(row))] if many and not fewer else files
            if many and not own:
                row.update(state=WAITING, alone=True, id=None, tries=0)
            else:
                self.end(row, own, None if many else error, took and took / len(rows))
        self.keep()

    def end(self, row, files=(), error=None, took=None):
        row.update(state=FAILED if error else DONE, error=error, files=list(files), took=took, ended=time.time())
        self.keep()

    def wait(self, why, rows=()):
        """The list stops here and says why. rows: those that have to be made again"""
        for row in rows:
            row.update(state=WAITING, id=None, tries=max(0, row["tries"] - 1))
        self.state.update(paused=True, why=why)
        self.keep()

    def restarted(self, written):
        """ComfyUI ended while a Run was going on. written(rows): the files that it had saved already."""
        rows = self.running()
        files = written(rows) if rows else []
        if len(rows) > 1 or files:
            self.finish(rows, files)
        elif rows and rows[0]["tries"] >= TRIES:
            self.end(rows[0], error=f"ComfyUI ended {rows[0]['tries']} times during this clip.")
        elif rows:
            rows[0].update(state=WAITING, id=None)
            self.keep()

    def do(self, what, i=None):
        if not self.state:
            return
        if what == "pause":
            self.state.update(paused=True, why=None)
        elif what == "go":
            self.state.update(paused=False, why=None)
        elif what == "again":                                        # those that failed, or one row
            for k, r in enumerate(self.rows):
                if (i is None and r["state"] == FAILED or k == i and r["state"] in (FAILED, LEFT, DONE)) and not r.get("wrong"):
                    r.update(state=WAITING, error=None, tries=0, files=[], took=None, id=None)
            self.state.update(paused=False, why=None)
        elif what == "leave":
            for k, r in enumerate(self.rows):
                if (i is None or k == i) and r["state"] == WAITING:
                    r["state"] = LEFT
        elif what == "clear":
            if self.running():
                return
            self.state = {"jobs": [], "rows": [], "paused": False, "why": None}
        else:
            raise Wrong(f"Unknown: {what}")
        self.keep()

    def left(self, now=None):
        """The seconds until all is done, from the estimate and what the clips really took. None: unknown."""
        took = [(r["took"], r["expected"]) for r in self.rows if r["state"] == DONE and r["took"]]
        pairs = [(t, e) for t, e in took if e]
        rate = sum(t for t, _ in pairs) / sum(e for _, e in pairs) if pairs else 1.
        usual = sum(t for t, _ in took) / len(took) if took else None
        total, going = 0., len(self.running())
        for r in self.rows:
            if r["state"] not in (WAITING, RUNNING):
                continue
            s = r["expected"] * rate if r["expected"] else usual
            if s is None:
                return None
            total += max(0., s - ((now or time.time()) - r["since"]) / going) if r["state"] == RUNNING and r.get("since") else s
        return total

    def show(self, now=None):
        """What the page gets"""
        if not self.rows:
            return {"rows": []}
        left = self.left(now)
        count = {s: sum(r["state"] == s for r in self.rows) for s in (WAITING, RUNNING, DONE, FAILED, LEFT)}
        return {"rows": [{k: r[k] for k in ("name", "state", "error", "files", "took", "wrong")} for r in self.rows], "count": count, "paused": self.state["paused"], "why": self.state["why"], "left": left and round(left, -1),
                "folder": self.state["jobs"][-1]["name"], "signs": [j.get("sign") for j in self.state["jobs"]]}
