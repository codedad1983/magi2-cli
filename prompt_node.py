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


# The timeline: a text that the page draws as blocks, and that one can also write by hand. "10 s" is the clip, "0-3 action: She opens the door" a block, "5 cut" a cut. Further lines belong to the block above.
_AT = r"((?:\d+:)?\d+(?:[.,]\d+)?)\s*(?:s|sec|seconds)?"
_LENGTH, _CUT = re.compile(rf"^{_AT}$", re.I), re.compile(rf"^{_AT}\s*:?\s*cut$", re.I)
_BLOCK = re.compile(rf"^{_AT}\s*(?:-|–|to)\s*{_AT}\s*(action|speech|camera)\s*:\s*(.*)$", re.I)


def _seconds(text):
    minutes, _, rest = text.replace(",", ".").rpartition(":")
    return round(int(minutes or 0) * 60 + float(rest), 2)


def read_timeline(text, notes=None):
    """(seconds, [(row, start, end, words)], [cuts]) of the text above, with what lies inside the clip. Without a length, the last block ends the clip. notes: a list that takes what is left out, and why."""
    length, blocks, cuts, other = 0, [], [], []
    for line in map(str.strip, (text or "").splitlines()):
        if block := _BLOCK.match(line):
            blocks.append([block[3].lower(), *sorted((_seconds(block[1]), _seconds(block[2]))), block[4]])
        elif cut := _CUT.match(line):
            cuts.append(_seconds(cut[1]))
        elif not blocks and (whole := _LENGTH.match(line)):
            length = _seconds(whole[1])
        elif blocks:
            blocks[-1][3] += "\n" + line
        elif line:
            other.append(line)
    blocks = [(row, start, end, _text(words)) for row, start, end, words in blocks if words.strip()]
    length = length or max([end for _, _, end, _ in blocks] + cuts, default=0)
    late = [words for _, start, _, words in blocks if start >= length]
    for wrong, why in (other, "This is not a block, such as '0-3 action: She opens the door'"), (late, f"This begins after the end of the clip ({length:g} s)"):
        if wrong and notes is not None:
            notes.append(f"{why}, so it is left out: {' | '.join(wrong)[:300]}")
    return length, sorted(((row, start, min(end, length), words) for row, start, end, words in blocks if start < length), key=lambda one: one[1]), sorted({cut for cut in cuts if 0 < cut < length})


def shots(text):
    """The clip between its cuts: [dict(start, end, action, speech, camera)], each row a list of (start, end, words). An action or a camera move that goes over a cut is in both shots; a line is spoken once, where most of it lies."""
    length, blocks, cuts = read_timeline(text)
    if not blocks and not cuts:
        return []
    found = [dict(start=a, end=b, action=[], speech=[], camera=[]) for a, b in zip([0, *cuts], [*cuts, length])]
    for row, start, end, words in blocks:
        share = [min(end, shot["end"]) - max(start, shot["start"]) for shot in found]
        for i, shot in enumerate(found):
            if i == share.index(max(share)) or row != "speech" and share[i] > .25:
                shot[row].append((max(start, shot["start"]), min(end, shot["end"]), words))
    return found


def _clock(start, end):
    return "-".join(f"{int(round(at, 1) // 60):02}:{round(at, 1) % 60:04.1f}" for at in (start, end))


def _spoken(blocks):
    """[(start, end, who, how, words)]. Several speakers in one block share its seconds by the number of their words."""
    found = []
    for start, end, words in blocks:
        lines = speech(words)
        size, at = [max(1, len(line[2].split())) for line in lines], start
        for line, part in zip(lines, size):
            found.append((at, at + (end - start) * part / sum(size), *line))
            at = found[-1][1]
    return found


def _whole(shot, blocks):
    return len(blocks) == 1 and blocks[0][:2] == (shot["start"], shot["end"])


def _segment(shot):
    """One shot as Sand.ai's prompt helper writes it: 'timestamp_range', what happens, the camera, and with several actions the seconds of each."""
    action, camera = ([(start, end, _flat(words)) for start, end, words in shot[row]] for row in ("action", "camera"))
    moves = camera[0][2] if _whole(shot, camera) else ", then ".join(f"{words.rstrip('.')} ({_clock(start, end)})" for start, end, words in camera)
    return dict(segment_basic_info=dict(timestamp_range=_clock(shot["start"], shot["end"]), segment_description=" ".join(_sentence(words) for _, _, words in action), camera_delta=dict(camera_movement=dict(type=moves))),
                causal_events=[] if _whole(shot, action) else [dict(event_id=f"event {i}", timestamp_range=_clock(start, end), trigger=_sentence(words)) for i, (start, end, words) in enumerate(action, 1)],
                audio=dict(dialogue_lines=[dict(timestamp=_clock(start, end), speaker=who or "", text=words, delivery=how) for start, end, who, how, words in _spoken(shot["speech"])]))


def _shot_text(number, shot):
    """The same as sentences: 'Shot 2 (3-5 s): …'. number 0: the clip has no cuts."""
    when = lambda start, end: f"{round(start, 1):g}-{round(end, 1):g} s"
    from_to = lambda start, end: f"rom {round(start, 1):g} to {round(end, 1):g} seconds"
    text = " ".join([*(("" if _whole(shot, shot["action"]) else f"F{from_to(start, end)}: ") + _sentence(_flat(words)) for start, end, words in shot["action"]),
                     *(f"Camera{'' if _whole(shot, shot['camera']) else ' f' + from_to(start, end)}: {_sentence(_flat(words))}" for start, end, words in shot["camera"]),
                     *(f"F{from_to(start, end)}: {_says(who, how, words)}" for start, end, who, how, words in _spoken(shot["speech"]))])
    return f"Shot {number} ({when(shot['start'], shot['end'])}): {text}".rstrip(": ") + ("" if text else ".") if number else text



def sentences(scene="", what_happens="", camera="", speech_="", sounds="", music=NONE, style="", shot="", camera_moves="", light="", look="", sound="", timeline=""):
    sounds, music = _heard(sound, sounds, music)
    timed = shots(timeline)
    timed = [_shot_text(i if len(timed) > 1 else 0, shot) for i, shot in enumerate(timed, 1)]
    scene, action, camera, sounds, style = _text(scene), _text(what_happens), _flat(camera), _text(sounds), _flat(style)
    if camera and not re.search(r"\bcamera\b", camera, re.I):
        camera = f"The camera {camera[0].lower()}{camera[1:]}" if MOVES.match(camera) else f"Camera: {camera}"
    if sounds and not re.match(r"(audio|sounds?)\s*:", sounds, re.I):
        sounds = f"Audio: {sounds}"
    parts = [_chosen(LOOK, look), _sentence(style), _chosen(SHOT, shot), _chosen(LIGHT, light), *map(_sentence, (scene, action)), "\n\n".join(filter(None, timed)), " ".join(_says(*line) for line in speech(speech_)), _chosen(CAMERA_MOVES, camera_moves), _sentence(camera), _sentence(sounds)]
    if not any(parts):
        return ""
    parts = [part for part in (*parts, _music(music, sounds)) if part]
    return ("\n\n" if any("\n" in part for part in parts) else " ").join(parts)


def headings(scene="", what_happens="", camera="", speech_="", sounds="", music=NONE, style="", shot="", camera_moves="", light="", look="", sound="", timeline=""):
    """The same under the headings of Sand.ai's prompt helper. Every paragraph or 'Shot 2' of what_happens is a scene of its own. With a timeline, its cuts make the scenes, and what_happens describes the whole clip."""
    sounds, music = _heard(sound, sounds, music)
    said, sounds, light = speech(speech_), _flat(sounds), _chosen(LIGHT, light)
    style, camera = (" ".join(filter(None, some)) for some in ((_chosen(LOOK, look), _flat(style)), (_chosen(SHOT, shot), _chosen(CAMERA_MOVES, camera_moves), _flat(camera))))
    timed = shots(timeline)
    if not any(map(_flat, (scene, what_happens, camera, sounds, style, light))) and not said and not timed:
        return ""
    scenes = [dict(segment_basic_info=dict(segment_description=_flat(part))) for part in re.split(r"\n\s*\n|\n(?=(?:shot|scene)\b)", _text(what_happens), flags=re.I) if part.strip()] or [{}]
    whole, length = "", None
    if timed:
        told, scenes, length = scenes, list(map(_segment, timed)), round(timed[-1]["end"], 1)
        if len(told) == len(scenes) and told[0] and not any(shot["action"] for shot in timed):       # what happens is typed above, a paragraph for each shot
            for one, typed in zip(scenes, told):
                one["segment_basic_info"]["segment_description"] = typed["segment_basic_info"]["segment_description"]
        else:
            whole = _flat(what_happens)
    scenes[-1].setdefault("audio", dict(dialogue_lines=[]))["dialogue_lines"] += [dict(speaker=who or "", text=words, delivery=how) for who, how, words in said]
    return markdown(dict(global_layer=dict(context=_flat(scene), description=whole, aesthetics=dict(style=_flat(style)), audio_baseline=dict(ambience=" ".join(filter(None, (_sentence(sounds), _music(music, sounds))))), video_metadata=dict(duration=length),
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


LAYOUTS = "global_layer", "dynamic_layer", "global_caption", "shot_timeline", "audio_event_timeline"      # of Sand.ai's prompt helper: one is enough, since an assistant may leave out empty ones
_LAYOUT = re.compile(rf"[\"“”]({'|'.join(LAYOUTS)})[\"“”]\s*:")


def _json_at(text, begin="{", typographic=False):
    """(object, text before it, text after it) of the first JSON object in text, also with line breaks in its strings or a comma too many. typographic: also with “ ” as its quotation marks. None: there is none."""
    comma = lambda t: re.sub(r",(\s*[}\]])", r"\1", t)
    at = text.find(begin)
    for one in (text[at:], comma(text[at:]), *([comma(re.sub("[“”]", '"', text[at:]))] if typographic else [])) if at >= 0 else ():
        try:
            found, end = json.JSONDecoder(strict=False).raw_decode(one)
            return (found, text[:at], one[end:]) if found else None
        except ValueError:
            pass


def _json(text):
    return (_json_at(text) or (None,))[0]


def _unpacked(found, stop=()):
    """{"prompt": {...}} -> what is in it. stop: names whose content keeps its name"""
    while isinstance(found, dict) and len(found) == 1 and re.search(r"prompt|caption$|^(result|output|answer|text|json)$", next(iter(found)), re.I) and isinstance(next(iter(found.values())), str if next(iter(found)) in stop else (str, dict)):
        found = next(iter(found.values()))
    return found


def rendered(text):
    """A prompt that holds the JSON of Sand.ai's prompt helper -> the headings that MAGI-2 was trained with. What stands before and after it stays, but not an assistant's words around a ``` block.
    Every other text comes back as it is."""
    if not _LAYOUT.search(text or ""):
        return text
    block = re.search(r"```[^\n`]*\n(.*?)```", text, re.S)
    inside = (block[1] if block and _LAYOUT.search(block[1]) else text).strip()
    hit = _json_at(inside, "[" if inside.startswith("[") else "{", typographic=True)
    if hit and inside.startswith("[") and not isinstance(hit[0], list):
        hit = None
    parts = [_unpacked(one, LAYOUTS) for one in (hit[0] if isinstance(hit[0], list) else [hit[0]])] if hit else []
    if not parts or not all(isinstance(one, str) or isinstance(one, dict) and any(name in one for name in LAYOUTS) for one in parts):
        if inside[:1] in "[{":
            logging.getLogger("MAGI-2 Home").warning("Prompt: the JSON is not complete, so it is used as plain text. Copy the whole answer again.")
        return text
    before, after = hit[1].strip(), hit[2].strip()
    made = "\n".join(one if isinstance(one, str) else markdown(one) for one in parts)
    return "\n\n".join(filter(None, (before, made.strip(), after))) if before or after else made


def from_answer(text):
    """An assistant's answer as a prompt: JSON becomes headings; of other text only the prompt itself stays."""
    text = (text or "").strip()
    found = _unpacked(_json(text))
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
    OUTPUT_TOOLTIPS = ("The finished prompt, for 'prompt' of 'MAGI-2 Home Text Encode'. To read it, connect 'Preview as Text'.",)
    FUNCTION = "write"
    DESCRIPTION = "Writes the prompt from single fields and menus, in the order that suits MAGI-2. Empty fields are left out. Press Examples for a scene to change."

    @classmethod
    def INPUT_TYPES(cls):
        box = lambda placeholder, tooltip, **more: ("STRING", {"multiline": True, "default": "", "dynamicPrompts": True, "placeholder": placeholder, "tooltip": tooltip, **more})
        menu = lambda words, tooltip: ([AS_WRITTEN, *words], {"default": AS_WRITTEN, "tooltip": tooltip})
        row = lambda tooltip: ("STRING", {"default": "", "tooltip": tooltip})
        return {"required": {
            "scene": box("Scene: a snowy pine forest in the morning. A woman of about thirty in a green wool hat …", "Where it is, the light, and who is there: age, hair, clothes. References are called ref_1, ref_2, or @Image1, @Video1, @Audio1."),
            "what_happens": box("What happens: a moose walks past behind her. Then she looks into the camera …", "One thing after the other. About one or two actions fit into 5 seconds. For several scenes, start each one on a new line: Shot 1. …"),
            "camera": row("What the camera does. For example: stays still. Or: follows her from behind, at eye level."),
            "speech": box("Speech: The woman (whispering): They are hard to spot.", "One line for each speaker: who (how): the words. Quotation marks are added. About 12 words fit into 5 seconds."),
            "sounds": box("Sounds: hooves in the snow, one deep snort", "What one hears besides the voices."),
            "music": ([NONE, QUIET, SOUNDS], {"default": NONE, "tooltip": "none: the prompt says 'No music.' quiet: quiet music in the background. For music of your own, choose 'described in sounds' and describe it there."}),
            "style": row("How the clip looks. For example: realistic. Or: hand-drawn cartoon, soft colors."),
            "from_assistant": box("Or the answer of an AI assistant", "Used instead of all fields above. Takes a finished prompt, or the JSON of Sand.ai's prompt helper.", dynamicPrompts=False),
        }, "optional": {
            "layout": ([SENTENCES, HEADINGS], {"default": SENTENCES, "advanced": True, "tooltip": "sentences: running text. headings: the fields under the headings of Sand.ai's prompt helper, one scene for each paragraph or Shot of what_happens."}),
            "shot": menu(SHOT, "How close the camera is, and from where it looks. as written: only what your text says."),
            "camera_moves": menu(CAMERA_MOVES, "How the camera moves. What you wrote in 'camera' comes after it."),
            "light": menu(LIGHT, "The light of the clip."),
            "look": menu(LOOK, "Film, phone, cartoon and so on. What you wrote in 'style' comes after it."),
            "sound": menu(SOUND, "What one hears in the background, or music. What you wrote in 'sounds' comes after it."),
            "timeline": box("10 s\n0-3 action: She opens the door\n3-6 speech: The woman (whispering): Who is there?\n0-6 camera: slowly closer\n6 cut", "Experimental. What happens, what is said and what the camera does, second by second. The page shows it as blocks. The fields above stay in use.", dynamicPrompts=False),
        }}

    def write(self, scene, what_happens, camera, speech, sounds, music, style, from_assistant="", layout=SENTENCES, shot=AS_WRITTEN, camera_moves=AS_WRITTEN, light=AS_WRITTEN, look=AS_WRITTEN, sound=AS_WRITTEN, timeline=""):
        menus = [shot, camera_moves, light, look, sound]
        if (from_assistant or "").strip():
            if any((one or "").strip() for one in (scene, what_happens, camera, speech, sounds, style, timeline)) or any(one != AS_WRITTEN for one in menus):
                logging.getLogger("MAGI-2 Home").info("Prompt: from_assistant is filled in, so the other fields are not used.")
            return (from_answer(from_assistant),)
        if any(_LAYOUT.search(one or "") for one in (scene, what_happens)):      # also without its braces, which ComfyUI takes for a choice
            logging.getLogger("MAGI-2 Home").warning("Prompt: the JSON of Sand.ai's prompt helper belongs into from_assistant, which makes a prompt of it.")
        notes = []
        read_timeline(timeline, notes)
        for note in notes:
            logging.getLogger("MAGI-2 Home").warning("Prompt, timeline: %s", note)
        return ((headings if layout == HEADINGS else sentences)(scene, what_happens, camera, speech, sounds, music, style, *menus, timeline),)


def routes(server):
    """The page shows the finished prompt while one types."""
    from aiohttp import web

    @server.routes.post("/magi2_home/prompt")
    async def prompt(request):
        try:
            given = await request.json()
            fields = {name: str(given.get(name) or usual) for name, usual in dict(scene="", what_happens="", camera="", speech="", sounds="", music=NONE, style="", from_assistant="", layout=SENTENCES, **dict.fromkeys(("shot", "camera_moves", "light", "look", "sound"), AS_WRITTEN), timeline="").items()}
            layout, _ = fields.pop("layout"), fields.pop("from_assistant")
            return web.json_response({"prompt": (headings if layout == HEADINGS else sentences)(speech_=fields.pop("speech"), **fields)})
        except (ValueError, AttributeError) as e:
            return web.json_response({"error": str(e)}, status=400)


try:
    from server import PromptServer
    if getattr(PromptServer, "instance", None):
        routes(PromptServer.instance)
except ImportError:                                                  # outside ComfyUI
    pass

NODE_CLASS_MAPPINGS = {"MAGI2HomePrompt": MAGI2HomePrompt}
NODE_DISPLAY_NAME_MAPPINGS = {"MAGI2HomePrompt": "MAGI-2 Home Prompt"}
