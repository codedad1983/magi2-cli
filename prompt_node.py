"""The node 'MAGI-2 Home Prompt': puts scene, action, speech and sounds into the order that MAGI-2 knows. Plain Python, without torch."""
import json, logging, re

NONE, QUIET, SOUNDS = "none", "quiet", "described in sounds"
SENTENCES, HEADINGS = "sentences", "headings"
OPEN, CLOSE = "\"“”„«»「『", "\"”“«»」』"                              # quotation marks around spoken words
SAID = re.compile(rf"^(?P<who>[^{OPEN}:：]{{1,120}}?)\s*(?:[(（](?P<how>[^()（）]*)[)）])?\s*(?:[:：](?=\s|$|[{OPEN}])|：)\s*(?P<words>.*)$")
VERB = re.compile(r"\b(says?|asks?|answers?|repl(?:y|ies)|whispers?|shouts?|screams?|yells?|calls?|mutters?|murmurs?|sings?|adds?|continues?|speaks?)\b", re.I)
HOW = re.compile(r",\s*((?:in|with|\w+ing|\w+ly)\b.*)$", re.I)             # The woman, whispering: ...
MOVES = re.compile(r"(stays|stands|remains|holds|follows|tracks|moves|pans|tilts|zooms|circles|orbits|rises|sinks|glides|drifts|flies|pushes|pulls|turns|looks|starts|shakes|walks|runs)\b", re.I)
NOBODY = re.compile(r"^(none|no speech|no dialogue|no one speaks|nobody speaks|no voices?)[.!]?$", re.I)


def _flat(text):
    return re.sub(r"[ \t]+", " ", re.sub(r"\s*\n\s*", " ", text or "")).strip()


def _start(text):
    return text if re.match(r"(ref|figure|video|audio)_\d", text) else text[:1].upper() + text[1:]


def _sentence(text):
    text = text.strip()
    return _start(text) + ("" if not text or text[-1] in ".!?…。！？:;" + CLOSE else ".")


def _text(text):
    """What was typed: its paragraphs stay, spaces at the ends of lines go."""
    return re.sub(r"\n{3,}", "\n\n", "\n".join(re.sub(r"[ \t]+", " ", line).strip() for line in (text or "").replace("\r\n", "\n").replace("\r", "\n").split("\n"))).strip()


def speech(text):
    """[(who, how, words)] of lines like 'The woman (whispering): Hello'. A line without a speaker goes on with the words before it. who is None: the line has quotation marks of its own and stays as it is."""
    found = []
    for line in filter(None, (line.strip() for line in _text(text).split("\n"))):
        said = SAID.match(line)
        words = said["words"].strip() if said else line
        quoted = words[:1] in OPEN and any(mark in words[1:] for mark in CLOSE) if words else False
        if quoted or not said and re.search(rf"[{OPEN}].+[{CLOSE}]", line) or NOBODY.match(line):
            found.append([None, "", line])
        elif said:
            who, how = said["who"].strip(), (said["how"] or "").strip()
            if not how and not VERB.search(who) and HOW.search(who):
                who, how = HOW.sub("", who), HOW.search(who)[1]
            found.append([who, how, words.lstrip(OPEN)])
        elif found and found[-1][0] is not None:
            found[-1][2] = f"{found[-1][2]} {line}".strip()
        else:
            found.append(["a voice", "", line.lstrip(OPEN)])
    return [(who, how, words if who is None else re.sub(r"[\"“”„«»]", "'", words)) for who, how, words in found if words]


def _says(who, how, words):
    return _sentence(words) if who is None else f"{_start(who)}{'' if VERB.search(who) else ' says'}{f', {how}' if how else ''}: \"{words}\""


def _music(music, sounds):
    return "" if music == SOUNDS or music == NONE and re.search(r"\bno (background )?music\b", sounds, re.I) else "No music." if music == NONE else "Quiet music in the background."


def sentences(scene="", what_happens="", camera="", speech_="", sounds="", music=NONE, style=""):
    scene, action, camera, sounds, style = _text(scene), _text(what_happens), _flat(camera), _text(sounds), _flat(style)
    if camera and not re.search(r"\bcamera\b", camera, re.I):
        camera = f"The camera {camera[0].lower()}{camera[1:]}" if MOVES.match(camera) else f"Camera: {camera}"
    if sounds and not re.match(r"(audio|sounds?)\s*:", sounds, re.I):
        sounds = f"Audio: {sounds}"
    parts = [*map(_sentence, (style, scene, action)), " ".join(_says(*line) for line in speech(speech_)), _sentence(camera), _sentence(sounds)]
    if not any(parts):
        return ""
    parts = [part for part in (*parts, _music(music, sounds)) if part]
    return ("\n\n" if any("\n" in part for part in parts) else " ").join(parts)


def headings(scene="", what_happens="", camera="", speech_="", sounds="", music=NONE, style=""):
    """The same under the headings of Sand.ai's prompt helper. Every paragraph or 'Shot 2' of what_happens is a scene of its own."""
    said, sounds = speech(speech_), _flat(sounds)
    if not any(map(_flat, (scene, what_happens, camera, sounds, style))) and not said:
        return ""
    scenes = [dict(segment_basic_info=dict(segment_description=_flat(part))) for part in re.split(r"\n\s*\n|\n(?=(?:shot|scene)\b)", _text(what_happens), flags=re.I) if part.strip()] or [{}]
    scenes[-1]["audio"] = dict(dialogue_lines=[dict(speaker=who or "", text=words, delivery=how) for who, how, words in said])
    return markdown(dict(global_layer=dict(context=_flat(scene), aesthetics=dict(style=_flat(style)), audio_baseline=dict(ambience=" ".join(filter(None, (_sentence(sounds), _music(music, sounds))))),
                                           camera_cinematography=dict(overall_camera_style=_flat(camera))), dynamic_layer=dict(timeline_segments=scenes)))


def _filled(value):
    if isinstance(value, dict):
        return {str(k): v for k, v in ((k, _filled(v)) for k, v in value.items()) if v not in (None, {}, [])}
    if isinstance(value, list):
        return [v for v in map(_filled, value) if v not in (None, {}, [])]
    return None if isinstance(value, str) and not value.strip() else value


def markdown(data):
    """The text that MAGI-2 was trained with, from the JSON of Sand.ai's prompt helper: the same characters as render_markdown in its code."""
    out, plain = [], lambda v: not isinstance(v, (dict, list))
    line = lambda v: re.sub(r"\r\n|\n", r"\\n", v).replace("\r", "\\r").replace("\t", "\\t") if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
    short = lambda v: plain(v) or isinstance(v, list) and all(map(plain, v))
    head = lambda level, title: out.extend(["#" * level + " " + title if level < 7 else f"*{title}*", ""])

    def fields(some, level):
        for i, (key, value) in enumerate(sorted(some.items(), key=lambda one: not short(one[1]))):
            if i and not plain(value):
                out.append("")
            put(key, value, level)

    def put(key, value, level):
        if short(value):
            out.append(f"{key}:" + " | ".join(map(line, value if isinstance(value, list) else [value])))
            return
        head(level, key)
        fields(value, level + 1) if isinstance(value, dict) else items(key, value, level)

    def items(name, some, level):
        for i, value in enumerate(some, 1):
            if plain(value):
                out.append(f"{name}{i}:{line(value)}")
                continue
            head(level + 1, f"{name}{i}")
            if isinstance(value, dict):
                fields(value, level + 2)
                out.append("")
            else:
                items("item", value, level + 2)

    for key, value in _filled(data).items():
        out.append("")
        put(key, value, 1)
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(one.rstrip() for one in out)).strip("\n")
    return text and text + "\n"


def _json(text):
    """The first JSON object in text, also with line breaks in its strings or a comma too many. None: there is none."""
    at = text.find("{")
    for one in (text[at:], re.sub(r",(\s*[}\]])", r"\1", text[at:])) if at >= 0 else ():
        try:
            found = json.JSONDecoder(strict=False).raw_decode(one)[0]
            return found if isinstance(found, dict) and found else None
        except ValueError:
            pass


def from_answer(text):
    """An assistant's answer as a prompt: JSON becomes headings; of other text only the prompt itself stays."""
    text = (text or "").strip()
    found = _json(text)
    while isinstance(found, dict) and len(found) == 1 and re.search(r"prompt|caption$|^(result|output|answer|text|json)$", next(iter(found)), re.I) and isinstance(next(iter(found.values())), (str, dict)):
        found = next(iter(found.values()))
    if isinstance(found, dict) and found:
        return markdown(found)
    if isinstance(found, str) and found.strip():
        return found.strip()
    if text.startswith("{") or re.search(r"\"(global_layer|global_caption)\"", text):
        logging.getLogger("MAGI-2 Home").warning("Prompt: the JSON in from_assistant is not complete, so it is used as plain text. Copy the whole answer again.")
    block = re.search(r"```[^\n`]*\n(.*?)```", text, re.S)
    text = _text(re.sub(r"^\**(final |finished )?prompt\**\s*:\**\s*", "", (block[1] if block else text).strip(), flags=re.I))
    return text[1:-1].strip() if len(text) > 1 and text[0] in OPEN and text[-1] in CLOSE and not re.search(rf"[{OPEN}{CLOSE}]", text[1:-1]) else text


class MAGI2HomePrompt:
    CATEGORY = "MAGI-2 Home"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("prompt",)
    OUTPUT_TOOLTIPS = ("The finished prompt. Connect it to 'prompt' of 'MAGI-2 Home Text Encode', and 'Preview as Text' to read it.",)
    FUNCTION = "write"
    DESCRIPTION = "Writes the prompt from single fields, in the order that suits MAGI-2. Empty fields are left out. Or takes the answer of an AI assistant."

    @classmethod
    def INPUT_TYPES(cls):
        box = lambda placeholder, tooltip, **more: ("STRING", {"multiline": True, "default": "", "dynamicPrompts": True, "placeholder": placeholder, "tooltip": tooltip, **more})
        row = lambda tooltip: ("STRING", {"default": "", "tooltip": tooltip})
        return {"required": {
            "scene": box("Scene: a snowy pine forest in the morning. A woman of about thirty in a green wool hat …", "Where it is, the light, and who is there: age, hair, clothes. References are called ref_1, ref_2, or @Image1, @Video1, @Audio1."),
            "what_happens": box("What happens: a moose walks past behind her. Then she looks into the camera …", "One thing after the other. About one or two actions fit into 5 seconds. For several scenes, start each one on a new line: Shot 1. …"),
            "camera": row("For example: stays still. Or: follows her from behind, at eye level."),
            "speech": box("Speech: The woman (whispering): They are hard to spot.", "One line for each speaker: who (how): the words. Quotation marks are added. About 12 words fit into 5 seconds."),
            "sounds": box("Sounds: hooves in the snow, one deep snort", "What one hears besides the voices."),
            "music": ([NONE, QUIET, SOUNDS], {"default": NONE, "tooltip": "none writes 'No music.' into the prompt. For music of your own, choose 'described in sounds' and describe it there."}),
            "style": row("For example: realistic. Or: hand-drawn cartoon, soft colours."),
            "from_assistant": box("Or the answer of an AI assistant", "Used instead of all fields above. Takes a finished prompt, or the JSON of Sand.ai's prompt helper.", dynamicPrompts=False),
        }, "optional": {
            "layout": ([SENTENCES, HEADINGS], {"default": SENTENCES, "advanced": True, "tooltip": "sentences: running text. headings: the fields under the headings of Sand.ai's prompt helper, one scene for each paragraph or Shot of what_happens."}),
        }}

    def write(self, scene, what_happens, camera, speech, sounds, music, style, from_assistant="", layout=SENTENCES):
        if (from_assistant or "").strip():
            if any((one or "").strip() for one in (scene, what_happens, camera, speech, sounds, style)):
                logging.getLogger("MAGI-2 Home").info("Prompt: from_assistant is filled in, so the other fields are not used.")
            return (from_answer(from_assistant),)
        return ((headings if layout == HEADINGS else sentences)(scene, what_happens, camera, speech, sounds, music, style),)


NODE_CLASS_MAPPINGS = {"MAGI2HomePrompt": MAGI2HomePrompt}
NODE_DISPLAY_NAME_MAPPINGS = {"MAGI2HomePrompt": "MAGI-2 Home Prompt"}
