"""The node 'MAGI-2 Home Prompt': puts scene, action, speech and sounds into the order that MAGI-2 knows. Plain Python, without torch."""
import json, logging, re

NONE, QUIET, SOUNDS = "none", "quiet", "described in sounds"
SENTENCES, HEADINGS = "sentences", "headings"
OPEN, CLOSE = "\"“”„«»「『", "\"”“«»」』"                              # quotation marks around spoken words
SAID = re.compile(rf"^(?P<who>[^{OPEN}:：]{{1,120}}?)\s*(?:[(（](?P<how>[^()（）]*)[)）])?\s*(?:[:：](?=\s|$|[{OPEN}])|：)\s*(?P<words>.*)$")
VERB = re.compile(r"\b(says?|asks?|answers?|repl(?:y|ies)|whispers?|shouts?|screams?|yells?|calls?|mutters?|murmurs?|sings?|adds?|continues?|speaks?)\b", re.I)
HOW = re.compile(r",\s*((?:in|with|\w+ing|\w+ly)\b.*)$", re.I)             # The woman, whispering: ...
MOVES = re.compile(r"(stays|stands|remains|holds|follows|tracks|moves|pans|tilts|zooms|circles|orbits|rises|sinks|glides|drifts|flies|pushes|pulls|turns|looks|starts|shakes|walks|runs)\b", re.I)
# The menus: what one chooses -> what the prompt says, in the words of Sand.ai's prompt helpers, whose descriptions MAGI-2 was trained with
AS_WRITTEN = "as written"
SHOT = {
    "extreme close-up": "Extreme close-up, macro view, shallow depth of field.",
    "close-up": "Close-up at eye level, shallow depth of field.",
    "chest up": "Chest-up shot at eye level, shallow depth of field. The face and the mouth stay fully visible.",
    "medium shot": "Medium shot at eye level, moderate depth of field.",
    "whole body": "Medium-wide shot at eye level, the whole body in the frame, moderate depth of field.",
    "wide shot": "Wide shot at eye level, deep depth of field.",
    "two people": "Two-shot at eye level, both people in the frame, moderate depth of field.",
    "over the shoulder": "Over-the-shoulder shot at eye level, shallow depth of field.",
    "from below": "Low-angle shot, looking up.",
    "from above": "High-angle shot, looking down.",
    "straight down": "Overhead shot, looking straight down.",
    "through their eyes": "First-person view, seen directly through the eyes of the person.",
}
CAMERA_MOVES = {
    "stays still": "Static camera, the camera stays still.",
    "slowly closer": "Slow push-in, the camera moves steadily forward.",
    "slowly back": "Slow pull-back, the camera moves steadily backward.",
    "along the side": "Constant-speed side tracking, the camera moves along beside the action.",
    "follows from behind": "Stable gimbal follow, the camera follows from behind.",
    "backward in front": "Stable gimbal tracking, the camera moves backward in front at the same speed.",
    "turns left": "Slow pan, the camera turns to the left.",
    "turns right": "Slow pan, the camera turns to the right.",
    "tilts up": "Slow tilt, the camera tilts up.",
    "tilts down": "Slow tilt, the camera tilts down.",
    "circles around": "Measured orbit, the camera circles slowly around the subject.",
    "rises": "Sweeping crane movement, the camera rises.",
    "drone": "Slow drone push-in, the camera flies steadily forward.",
    "handheld": "Handheld camera with a subtle drift.",
}
LIGHT = {
    "soft daylight": "Broad diffuse daylight, soft-edged shadows with open detail.",
    "bright sun": "Bright direct sunlight, clear shadows, protected highlights.",
    "window": "Soft window light from the side, gentle ambient fill.",
    "low evening sun": "Golden hour, low warm sunlight from the side, long soft shadows.",
    "blue hour": "Blue hour, cool dim skylight, a few warm lamps.",
    "grey sky": "Overcast sky, even diffuse light, soft shadows.",
    "lamps in a room": "Warm practical lamps light the room, soft shadows.",
    "candles or fire": "Warm flickering firelight, deep soft shadows.",
    "street lamps at night": "Night, warm street lamps, dark surroundings with open shadow detail.",
    "neon": "Night, colourful neon light, reflections on wet surfaces.",
    "moonlight": "Night, cool moonlight, deep shadows with open detail.",
    "from behind": "Strong backlight, a bright rim of light around the subject.",
    "studio": "Soft studio light from the front and the side, plain background.",
}
LOOK = {
    "natural": "Natural documentary photograph, restrained true-to-life saturation.",
    "cinema": "Cinematic live-action film, gentle tonal transitions, natural film grain.",
    "phone video": "Casual realistic phone video.",
    "old home movie": "Old home movie on 8mm film, faded colours, visible grain, light scratches.",
    "black and white": "Black-and-white film, rich grey tones.",
    "drawn cartoon": "Hand-drawn 2D animation, clean outlines, flat colours.",
    "3D animation": "3D animated film, rounded shapes, soft global light.",
    "clay figures": "Stop-motion animation with clay figures, visible fingerprints in the clay.",
    "watercolour": "Animated watercolour painting, soft washes of colour on textured paper.",
    "paper cut-outs": "Stop-motion animation with layered paper cut-outs, small real shadows between the layers.",
    "pixel art": "Pixel art animation, large square pixels, a limited palette.",
}
SOUND = {
    "no music": "Only the natural sounds of the scene, no music.",
    "quiet room": "Quiet room tone.",
    "city": "Distant traffic, footsteps, faint voices.",
    "crowd": "The murmur of many voices, footsteps, clinking and rustling.",
    "forest": "Light wind in the leaves, birds.",
    "sea": "Waves rolling in, wind, distant gulls.",
    "rain": "Steady rain, drops on hard surfaces, water running off.",
    "storm": "Howling wind, heavy rain, low thunder.",
    "calm piano": "Calm solo piano music, slow tempo.",
    "warm guitar": "Warm acoustic guitar music, moderate tempo.",
    "tense strings": "Low sustained strings, slow tempo, rising intensity.",
    "big orchestra": "Sweeping orchestral music, strings and brass, strong intensity.",
    "electronic beat": "Electronic music with a steady beat, fast tempo.",
}
PLAYED = "calm piano", "warm guitar", "tense strings", "big orchestra", "electronic beat"       # these are music, so 'music: none' writes nothing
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


def _chosen(menu, name):
    """The words of a menu. A text that comes over a wire stays as it is."""
    return "" if not name or name == AS_WRITTEN else menu.get(name, _flat(name))


def _heard(sound, sounds, music):
    """(sounds, music) with the menu 'sound' in front of what was typed."""
    words = _chosen(SOUND, sound)
    if words:
        sounds = f"{_sentence(words)} {_start(re.sub(r'^(audio|sounds?)[ ]*:[ ]*', '', _text(sounds), flags=re.I))}".strip()
    return sounds, SOUNDS if sound in PLAYED and music == NONE else music


def sentences(scene="", what_happens="", camera="", speech_="", sounds="", music=NONE, style="", shot="", camera_moves="", light="", look="", sound=""):
    sounds, music = _heard(sound, sounds, music)
    scene, action, camera, sounds, style = _text(scene), _text(what_happens), _flat(camera), _text(sounds), _flat(style)
    if camera and not re.search(r"\bcamera\b", camera, re.I):
        camera = f"The camera {camera[0].lower()}{camera[1:]}" if MOVES.match(camera) else f"Camera: {camera}"
    if sounds and not re.match(r"(audio|sounds?)\s*:", sounds, re.I):
        sounds = f"Audio: {sounds}"
    parts = [_chosen(LOOK, look), _sentence(style), _chosen(SHOT, shot), _chosen(LIGHT, light), *map(_sentence, (scene, action)), " ".join(_says(*line) for line in speech(speech_)), _chosen(CAMERA_MOVES, camera_moves), _sentence(camera), _sentence(sounds)]
    if not any(parts):
        return ""
    parts = [part for part in (*parts, _music(music, sounds)) if part]
    return ("\n\n" if any("\n" in part for part in parts) else " ").join(parts)


def headings(scene="", what_happens="", camera="", speech_="", sounds="", music=NONE, style="", shot="", camera_moves="", light="", look="", sound=""):
    """The same under the headings of Sand.ai's prompt helper. Every paragraph or 'Shot 2' of what_happens is a scene of its own."""
    sounds, music = _heard(sound, sounds, music)
    said, sounds, light = speech(speech_), _flat(sounds), _chosen(LIGHT, light)
    style, camera = (" ".join(filter(None, some)) for some in ((_chosen(LOOK, look), _flat(style)), (_chosen(SHOT, shot), _chosen(CAMERA_MOVES, camera_moves), _flat(camera))))
    if not any(map(_flat, (scene, what_happens, camera, sounds, style, light))) and not said:
        return ""
    scenes = [dict(segment_basic_info=dict(segment_description=_flat(part))) for part in re.split(r"\n\s*\n|\n(?=(?:shot|scene)\b)", _text(what_happens), flags=re.I) if part.strip()] or [{}]
    scenes[-1]["audio"] = dict(dialogue_lines=[dict(speaker=who or "", text=words, delivery=how) for who, how, words in said])
    return markdown(dict(global_layer=dict(context=_flat(scene), aesthetics=dict(style=_flat(style)), audio_baseline=dict(ambience=" ".join(filter(None, (_sentence(sounds), _music(music, sounds))))),
                                           lighting_baseline=dict(conditions=light), camera_cinematography=dict(overall_camera_style=_flat(camera))), dynamic_layer=dict(timeline_segments=scenes)))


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
    DESCRIPTION = "Writes the prompt from single fields, and menus, in the order that suits MAGI-2. Empty fields are left out. Examples fills them with a scene to change. Or takes the answer of an AI assistant."

    @classmethod
    def INPUT_TYPES(cls):
        box = lambda placeholder, tooltip, **more: ("STRING", {"multiline": True, "default": "", "dynamicPrompts": True, "placeholder": placeholder, "tooltip": tooltip, **more})
        menu = lambda words, tooltip: ([AS_WRITTEN, *words], {"default": AS_WRITTEN, "tooltip": tooltip})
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
            "shot": menu(SHOT, "How close the camera is, and from where it looks. as written: only what your text says."),
            "camera_moves": menu(CAMERA_MOVES, "How the camera moves. What you wrote in 'camera' comes after it."),
            "light": menu(LIGHT, "The light of the clip."),
            "look": menu(LOOK, "Film, phone, cartoon and so on. What you wrote in 'style' comes after it."),
            "sound": menu(SOUND, "What one hears in the background, or music. What you wrote in 'sounds' comes after it."),
        }}

    def write(self, scene, what_happens, camera, speech, sounds, music, style, from_assistant="", layout=SENTENCES, shot=AS_WRITTEN, camera_moves=AS_WRITTEN, light=AS_WRITTEN, look=AS_WRITTEN, sound=AS_WRITTEN):
        menus = [shot, camera_moves, light, look, sound]
        if (from_assistant or "").strip():
            if any((one or "").strip() for one in (scene, what_happens, camera, speech, sounds, style)) or any(one != AS_WRITTEN for one in menus):
                logging.getLogger("MAGI-2 Home").info("Prompt: from_assistant is filled in, so the other fields are not used.")
            return (from_answer(from_assistant),)
        return ((headings if layout == HEADINGS else sentences)(scene, what_happens, camera, speech, sounds, music, style, *menus),)


NODE_CLASS_MAPPINGS = {"MAGI2HomePrompt": MAGI2HomePrompt}
NODE_DISPLAY_NAME_MAPPINGS = {"MAGI2HomePrompt": "MAGI-2 Home Prompt"}
