"""What 'MAGI-2 Home Talk' works out: where a recording has its pauses, the scenes between them, which words belong to which scene, and the prompt of each. Plain numpy, without torch."""
import math
import re

import numpy as np

GRID = .08                                                           # seconds: whole frames at 12.5 and at 25 frames per second, so no scene begins between two frames
HOP, WINDOW = .01, .03                                               # seconds between two measured points, and how much sound each of them hears
SHORTEST = .2                                                        # seconds of a pause. The silence before a t or a k is shorter
SMALL = 4.                                                           # a scene shorter than this is avoided
MOMENT = .5                                                          # seconds after the last word
REST = .4                                                            # typed words: more seconds for each scene. Without them the last syllable was cut
LAST = .6                                                            # and so many more after the last one, where the film ends: a voice that goes on from the scene before ends later
SENTENCE, COMMA, SPACE = 0., 1., 2.5                                 # what it costs to part the words there, as seconds beside the best place
SAID = "\"“”„«»「」『』"
NATURAL = "natural"
MANNER = {                                                           # how somebody speaks -> (how it sounds, how it looks, words per second)
    NATURAL: ("", "The face, the head and the hands move with the words.", 2.4),
    "calm": ("in a calm, even voice", "The face is relaxed, the gestures are small and slow.", 2.),
    "friendly": ("in a warm, friendly voice", "A light smile, a nod now and then, open hands.", 2.4),
    "excited": ("excited, fast and lively", "The eyes are wide, the eyebrows go up, the hands make quick, large gestures.", 2.9),
    "serious": ("in a serious, firm voice", "The gaze is steady, the head hardly moves, the hands stay low.", 2.1),
    "sad": ("in a quiet, sad voice", "The eyes are lowered now and then, the shoulders hang, the hands stay still.", 1.8),
    "angry": ("angry, in a loud, hard voice", "The eyebrows are drawn together, the head moves with every stressed word.", 2.6),
    "whispering": ("whispering", "The head stays where it is, the lips move clearly.", 2.1),
}


def grid(seconds):
    return round(seconds / GRID)


def loudness(wave, rate):
    """[channels, samples] -> the level in dB every HOP seconds"""
    wave = np.atleast_2d(np.asarray(wave, np.float32))
    hop, n = max(1, round(HOP * rate)), wave.shape[-1]
    count = max(1, math.ceil(n / hop))
    power = np.zeros(count)
    for one in wave:                                                 # channel by channel: a voice can sit in one of them
        square = np.zeros(count * hop)
        square[:n] = (one - (one.mean() if n else 0.)).astype(np.float64) ** 2
        power += square.reshape(count, hop).mean(1)
    k = max(1, round(WINDOW / HOP))
    return 10 * np.log10(np.convolve(power / len(wave), np.ones(k) / k, "same") + 1e-12)


def quiet(level):
    """Where nobody speaks: True for every point. The limit follows the recording: its own background, and how loud the speech in it is."""
    loud = np.percentile(level, 95)
    floor = max(np.percentile(level, 3), loud - 70)
    if loud < -90 or loud - floor < 6:                               # silence, or one even sound without a pause
        return np.full(len(level), bool(loud < -90))
    return level < max(loud - 40, floor + .25 * (loud - floor))


def pauses(wave, rate):
    """([(from, to)] in seconds of the pauses between the first and the last word, speech(a, b) -> seconds of speech between a and b)"""
    silent = quiet(loudness(wave, rate))
    edge = np.flatnonzero(np.diff(np.concatenate([[0], silent.astype(int), [0]])))
    found = [(a * HOP, b * HOP) for a, b in zip(edge[::2], edge[1::2]) if a > 0 and b < len(silent) and (b - a) * HOP >= SHORTEST - 1e-9]
    said = np.concatenate([[0], np.cumsum(~silent) * HOP])
    at = lambda t: float(said[min(len(said) - 1, max(0, round(t / HOP)))])
    return found, lambda a, b: at(b) - at(a)


def cuts(found, seconds, longest):
    """The scenes [(from, to)] of a recording, cut in its pauses. None is longer than `longest`, as far as there are pauses; the fewest scenes, the longest pauses, and none very short."""
    end = math.ceil(round((seconds + MOMENT) / GRID, 6)) * GRID
    if seconds <= longest:
        return [(0., end)]
    places = [(0., 0.)]
    for a, b in found:
        at = grid((a + b) / 2) * GRID
        if a + .04 < at < b - .04:                                   # a word near by keeps its first and last breath
            places.append((at, b - a))
    places.append((end, 0.))
    best = [(0., None)]                                              # for every place: (what the scenes up to there cost, the place before)
    for i in range(1, len(places)):
        options = []
        for j in range(i - 1, -1, -1):
            long = (seconds if i == len(places) - 1 else places[i][0]) - places[j][0]
            over = max(0., long - longest) if long > longest + 1e-6 else 0.
            options.append((best[j][0] + 1 + (20 + 10 * over if over else 0) + .5 * max(0., SMALL - long) + math.exp(-places[i][1] / .4), j))
            if over:                                                 # from further away it would be longer still
                break
        best.append(min(options))
    out, i = [], len(places) - 1
    while i:
        j = best[i][1]
        out.append((places[j][0], places[i][0]))
        i = j
    return out[::-1]


def clean(words):
    """What was typed, as one line, without quotation marks around it: the prompt has its own."""
    return re.sub(rf"[{SAID}]", "'", re.sub(r"\s+", " ", words).strip().strip(SAID).strip())


def typed(words):
    """The parts between lines of dashes"""
    return [p for p in map(clean, re.split(r"(?m)^[ \t]*-{3,}[ \t]*$", (words or "").replace("\r\n", "\n"))) if p]


def places(text):
    """[(where the text can be parted, what that costs)]"""
    found = {}
    for pattern, cost in ((r"\s+", SPACE), (r"[,;:–—]\s+|[，；：、]", COMMA), (r"[.!?…]+['’)\]]*\s+|[。！？]+['」』）]*", SENTENCE)):
        for hit in re.finditer(pattern, text):
            if 0 < hit.end() < len(text):
                found[hit.end()] = cost
    return sorted(found.items())


def share(text, spoken):
    """The words for each scene. spoken: how many seconds of speech each one has. Parts at the end of a sentence if one is near."""
    total, out, start, at = sum(spoken) or 1., [], 0, 0.
    some = places(text)
    for i, seconds in enumerate(spoken[:-1]):
        at += seconds
        free = [(abs(p / len(text) * total - at) + cost, p) for p, cost in some if p > start]
        end = min(free)[1] if free else len(text)
        out.append(text[start:end].strip())
        start = end
    return [*out, text[start:].strip()]


def speaking_time(text, words_per_second):
    """Seconds that these words take. Chinese, Japanese and Korean have no spaces between all words: there two signs count as one word."""
    signs = r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]"
    count = len(re.findall(signs, text)) / 2 + sum(bool(re.search(r"\w", one)) for one in re.sub(signs, " ", text).split())
    return count / words_per_second + .25 * max(0, len(re.findall(r"[.!?…。！？]+", text)) - 1)


def lines(text, longest, words_per_second):
    """Words without a recording -> [(words, seconds)], parted at the ends of sentences so that no scene is longer than `longest`."""
    out = []
    for part in typed(text):
        seconds = speaking_time(part, words_per_second)
        n = max(1, math.ceil(seconds / longest - 1e-9))
        out += [p for p in share(part, [seconds / n] * n) if p]
    return [(p, max(2., math.ceil((speaking_time(p, words_per_second) + 2 * MOMENT + REST + LAST * (i == len(out))) / GRID) * GRID)) for i, p in enumerate(out, 1)]


def prompt(words, manner, person, more="", first=True, voice=False):
    """The prompt of one scene, in the form of Sand.ai's examples. words: "" if they are not known. voice: ref_1 is a voice to imitate."""
    sounds, looks, _ = MANNER.get(manner, (manner, MANNER[NATURAL][1], 0))
    person = person.strip().rstrip(".") or "The person in the first picture"
    how = f" {sounds}" if sounds else ""
    into = "" if first else " into the camera"
    said = f"says{into}{how}{' with the voice from ref_1' if voice else ''}: \"{words}\"" if words else f"speaks{into}{how}."
    text = [f"{person} looks into the camera and {said}" if first else f"{person} finishes the last sentence, takes a breath, and then {said}",
            "The lips follow every word of the voice. The mouth opens only when the voice starts, and it is closed when the voice pauses.", looks]
    more = more.strip()
    if more:
        text.append(more if more[-1] in ".!?…。！？" else more + ".")
    text.append("One continuous shot, the camera stays still. Audio: the voice, close and clear. No music, no captions.")
    return ("ref_1: the voice. Keep its sound, its pitch and its way of speaking. Leave out the words and the noises.\n\n" if voice else "") + " ".join(text)


def sees(more):
    """What was typed first in `more` for the scenes themselves, such as 'memory: 8, overlap: 1' -> (these, the rest of the text)"""
    own = []
    while hit := re.match(r"\s*((?:memory|overlap)\s*[:=]\s*(?:\d+(?:\.\d+)?|sound))\s*s?\s*(?:[,;]|\n|$)\s*", more, re.I):
        own.append(hit[1])
        more = more[hit.end():]
    return own, more


def scenes(parts, own=(), voice=True, typed=False):
    """[(seconds, prompt)] as the text that 'MAGI-2 Home Scenes' reads. From the second scene on, the model sees only the last picture of the one before: with the seconds before it at half size,
    as other scenes have them, it cut to another view or mixed two. voice: a recording gives the voice. Without one, every scene sees and hears the last second before it, so that the voice stays.
    typed: the model says typed words, so the last of them needs the end that other scenes lose. own: what the user wants instead, from sees()."""
    if not any(line.lower().startswith("memory") for line in own):
        own = ["memory: 0", *(own or ([] if voice else ["overlap: 1"]))]
    return "\n---\n".join("\n".join([f"seconds: {seconds:.2f}", *(own if i else ()), *(["ending: yes"] if typed and i == len(parts) - 1 else ()), text]) for i, (seconds, text) in enumerate(parts))


def size(width, height, area):
    """The clip's size: the shape of the picture, about this many pixels, in steps of 16"""
    scale = math.sqrt(area / (width * height))
    return tuple(max(16, round(v * scale / 16) * 16) for v in (width, height))
