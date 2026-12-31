"""'MAGI-2 Home Scenes' and 'MAGI-2 Home Save Scene': several scenes, made one after the other. Every Run makes the next missing one, which goes on where the one before ends ('Continue Clip').
Everything lies in output/magi2_scenes/NAME, so the work goes on after a restart. Nothing is ever replaced: a scene made again is one more take.
Which takes belong together is not marked anywhere, it follows from them: a take fits if it has the scene's text and was made after the take chosen for the scene before. So a new take makes the later scenes outdated,
and an earlier take brings its own later scenes back."""
import copy
import hashlib
import json
import logging
import math
import os
import re
import uuid
import wave
from dataclasses import dataclass, field, replace
from fractions import Fraction

import torch

from . import cuts, early, system
from .alisson import OWN
from .continued import UNSEEN
from .inputs import INPUTS, NOTES, _resample, guide
from .long_times import Timed
from .settings import SetupError
from ..nodes import _samples, _say
from . import stills
from .settings import changed

log = logging.getLogger("MAGI-2 Home")
FOLDER = "magi2_scenes"
NEXT, AGAIN, ALL, STILL = RUNS = "next scene", "scene again", "all scenes", "still again"
HEADER = re.compile(r"\s*(seconds|seed|take|cut|memory(?:_seconds)?|overlap|seen_seconds|still|ending)\s*[:=]\s*([^\s,;]+)\s*[,;]?\s*", re.I)
YES, NO = ("yes", "true", "on", "1"), ("no", "false", "off", "0")
FLAGS = "cut", "ending"
NAMES = {"memory_seconds": "memory", "seen_seconds": "overlap"}
SOUND = "sound"                                                      # 'memory: sound': the scene hears the seconds before it, but sees only the last ones of them
RETAKE = 1000                                                        # how much the seed grows from take to take: the scenes themselves are 1 apart
SPARE = 1.                                                           # seconds more than asked for that lie ready for the next scene
TAIL = .24                                                           # seconds made in addition and cut off: at the end of a clip, the model lets the sound die away and the movement stop. 'ending: yes' keeps them: else the last word of a film can lose its last sound
TOGETHER = 10.                                                       # with this value of together, as many scenes are made in one pass as fit this PC. Any other is used as typed
SOFT = .004                                                          # seconds over which a step in the sound at a join fades


@dataclass(frozen=True)
class Scene:
    text: str
    seconds: float
    seed: object = None                                              # those typed above the scene. None: none
    take: object = None
    memory: object = None
    overlap: object = None
    cut: bool = False
    ending: bool = False                                             # the film ends with this scene
    still: object = None                                             # typed above the scene: False: none, a number, or the name of a picture. See stills.py
    picture: str = field(default="", compare=False)                  # what tells the picture it begins with from another
    first: int = field(default=1, compare=False)                     # its number in the text field, and that of the last one if several are made together
    last: int = field(default=1, compare=False)

    def remembers(self, seconds):
        """How many seconds of the clip before it the model gets as its memory. seconds: from the node"""
        return seconds or 5. if self.memory == SOUND else seconds if self.memory is None else self.memory

    def sees(self, scale):
        """At which size it sees them. 'memory: sound': it only hears them. 'memory: 5': it sees them too, also where the node lets it only hear"""
        return UNSEEN if self.memory == SOUND else .5 if self.memory and scale <= UNSEEN else scale

    @property
    def name(self):
        return f"Scene {self.first}" if self.first == self.last else f"Scenes {self.first} to {self.last}"


REFERENCE = re.compile(r"@?\bref_?\d+\b", re.I)                         # a picture, video or sound of 'References'


class Always(str):
    """What stands before every scene, and `people`: [(names, line)], each only for the scenes that name one of them. A model that reads of somebody shows them, also where they don't belong.
    A line can also say whom a reference shows, as in 'ref_1 Named [Bruno]: real face and body'. The model gets the reference in every scene, so one that no scene names goes to all: see of()."""
    def __new__(cls, text="", people=""):
        found, text = [], (text or "").strip()
        for line in filter(None, map(str.strip, (people or "").splitlines())):
            names, look = (re.split(r"\s*[:\uff1a]\s*|\s+[=\u2013\u2014-]\s+", line, maxsplit=1) + [""])[:2]
            shows = REFERENCE.findall(names)
            if shows:                                                                             # whom it shows stands behind it, or in brackets in what follows
                names = ",".join([re.sub(r"\b(?:named|called|is|and|shows?)\b|[\[\](){}\"]", ",", REFERENCE.sub(",", names), flags=re.I), *re.findall(r"\[([^\]]+)\]", look), *shows])
            names = [re.sub(r"^(?:the|an?)\s+", "", n.strip(), flags=re.I) for n in re.split(r"[,/\u3001\uff0c]", names) if n.strip()]
            if names and look:
                found.append((names, line if shows else f"{names[0][:1].upper()}{names[0][1:]}: {look}"))
            elif found:                                                                           # goes on with the line before
                found[-1] = found[-1][0], f"{found[-1][1]} {line}"
            else:                                                                                 # nobody's look: for every scene
                text = f"{text}\n\n{line}".strip()
        it = super().__new__(cls, text)
        it.people = found
        return it

    def unnamed(self, scenes):
        """The people that no scene names, so that nobody gets their look. Not those of a reference: of() gives them to all."""
        said = "\n".join(one.text for one in scenes)
        return [names[0] for names, line in self.people if not REFERENCE.search(line) and not any(named(n, said) for n in names)]

    def of(self, scenes):
        """For this film: what is said about a reference that none of its scenes names stands before every scene."""
        said = "\n".join(one.text for one in scenes)
        loose = [one for one in self.people if REFERENCE.search(one[1]) and not any(named(n, said) for n in one[0])]
        it = Always("\n\n".join(filter(None, (str(self), "\n".join(line for _, line in loose)))))
        it.people = [one for one in self.people if one not in loose]
        return it


def named(name, text):
    """Whether a text names somebody: the whole word, also as 'dogs' or 'the dog's'. In writing without spaces: anywhere."""
    if re.search(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]", name):
        return name in text
    return re.search(rf"(?<!\w){re.escape(name)}s?(?!\w)", text, re.I) is not None


def who(parts, always):
    """[(names, line)]: the people that one of these scenes names."""
    said = "\n".join(one.text for one in parts)
    return [(names, line) for names, line in getattr(always, "people", ()) if any(named(n, said) for n in names)]


def before(parts, always):
    """What stands before these scenes: the text for every scene, then those of its people that one of them names."""
    some = [line for _, line in who(parts, always)]
    return "\n\n".join(filter(None, (str(always), "\n".join(some))))


def together_as(parts, always=""):
    """Several scenes as one prompt for one pass. parts: [Scene]. Those with 'cut: yes' begin a new shot, the others go on in the same one."""
    always = before(parts, always)
    if len(parts) == 1:
        return f"{always}\n\n{parts[0].text}" if always else parts[0].text
    shots, at, lines = [], 0., []
    for i, one in enumerate(parts):
        if not i or one.cut:
            shots.append([])
        shots[-1].append((at, at + one.seconds, one.text))
        at += one.seconds
    lines.append(f"One continuous shot of {at:g} seconds, without a cut." if len(shots) == 1 else f"A clip of {at:g} seconds. {len(shots)} shots, joined by hard cuts.")
    if always:
        lines.append(always)
    for i, shot in enumerate(shots, 1):
        for k, (a, b, text) in enumerate(shot):
            when = f"from {a:g} to {b:g} seconds"
            word = "First" if not k else "At the end" if k == len(shot) - 1 else "Then"
            lines.append(f"{f'Shot {i}, ' if len(shots) > 1 and not k else f'{word}, '}{when}: {text}")
    return "\n\n".join(lines)


def parse(text, seconds=5., always="", together=0., takes=(), start=None, room=None, pictures=None):
    """The text field -> [Scene]. A line of three or more dashes lies between two scenes. A scene can begin with lines such as 'seconds: 5' or 'seconds: 5, seed: 7'.
    together: neighbours that last no longer than this in all become one Scene, made in one pass. One with a seed or a take of its own begins anew.
    takes, start: what is there already, as for chosen(). It stays as it was made, alone or together, whatever together says now.
    room: room(seconds, whether a scene comes before) -> whether the card and the RAM are enough for that in one pass.
    pictures: [Scene] -> the same with the picture that each begins with. Such a scene is made by itself or begins a pass."""
    scenes = one_by_one(text, seconds)
    return grouped(pictures(scenes) if pictures else scenes, always if isinstance(always, Always) else always.strip(), together, takes, start, room)


def one_by_one(text, seconds=5.):
    scenes = []
    for number, part in enumerate((p for p in re.split(r"(?m)^[ \t]*-{3,}[ \t]*$", text.replace("\r\n", "\n")) if p.strip()), 1):
        lines, known = part.strip().split("\n"), {}
        while lines:
            line, found = lines[0], []
            if hit := stills.OWN_LINE.match(line):
                found, line = [("still", hit[1])], ""
            while line.strip() and (hit := HEADER.match(line)):
                found.append((hit[1].lower(), hit[2]))
                line = line[hit.end():]
            if line.strip() or not found and lines[0].strip() or any(name in FLAGS and value.lower() not in YES + NO or name == "still" and stills.value(value, YES, NO) == "wrong" for name, value in found):       # a sentence: here the prompt begins
                break
            for name, value in found:
                name = NAMES.get(name, name)
                if name == "still":
                    known[name] = stills.value(value, YES, NO)
                    continue
                try:
                    known[name] = value.lower() in YES if name in FLAGS else int(value) if name in ("seed", "take") else SOUND if name == "memory" and value.lower() == SOUND else float(value.rstrip("s"))
                except ValueError:
                    raise SetupError(f"Scene {number}: '{name}: {value}' is not a number. Write it like '{name}: 5'.") from None
                if name not in FLAGS and known[name] != SOUND and not known[name] >= 0 or name == "seconds" and not known[name]:
                    raise SetupError(f"Scene {number}: '{name}: {value}' is too small. {'Write more than 0' if name == 'seconds' else 'Write 0 or more'}.")
            del lines[0]
        prompt = "\n".join(lines).strip()
        if not prompt:
            raise SetupError(f"Scene {number} has no prompt.")
        scenes.append(Scene(prompt, known.pop("seconds", float(seconds)), **known, first=number, last=number))
    if not scenes:
        raise SetupError("Write at least one scene. A line --- begins the next one.")
    return scenes


def grouped(scenes, always, together, takes, start, room=None):
    """[Scene] one by one -> [Scene] as they are made: first those that are there, as their takes were made, then the others, as many together as fit."""
    out, ways, last = [], {}, None                                   # last: the id of the take before. None: it is not there yet
    for i, one in enumerate(scenes):                                 # every scene alone, and with those after it
        n = next((j for j in range(i + 1, len(scenes)) if scenes[j].seed is not None or scenes[j].take is not None or scenes[j].picture), len(scenes))
        ends = {t.get("last", t["scene"]) for t in takes if t["scene"] == one.first}
        ways[i] = [replace(one, text=together_as(scenes[i:j], always), seconds=sum(x.seconds for x in scenes[i:j]), last=scenes[j - 1].last, ending=scenes[j - 1].ending) for j in range(i + 1, n + 1) if j in ends]

    def there(i, before):
        """(how the scene was made, its take), as chosen() takes it"""
        if scenes[i].take:
            return next(((w, t) for t in takes for w in ways[i] if (t["scene"], t.get("last", t["scene"]), t["take"]) == (w.first, w.last, w.take)), None)
        return next(((w, t) for t in reversed(takes) for w in ways[i] if fits(t, w, before, begins(w, not i, start))), None)

    i = 0
    while i < len(scenes):
        before = "" if not i or scenes[i].cut else last
        found = there(i, before) if before is not None else None
        if found:
            out.append(found[0])
            last = found[1]["id"]
        else:
            j, long, last = i + 1, scenes[i].seconds, None
            while j < len(scenes) and scenes[j].seed is None and scenes[j].take is None and not scenes[j].picture and long + scenes[j].seconds <= together + 1e-6 and not (scenes[j].cut and there(j, "")) \
                    and (room is None or room(long + scenes[j].seconds, i > 0 and not scenes[i].cut)):
                long, j = long + scenes[j].seconds, j + 1
            out.append(replace(scenes[i], text=together_as(scenes[i:j], always), seconds=sum(x.seconds for x in scenes[i:j]), last=scenes[j - 1].last, ending=scenes[j - 1].ending))
        i = out[-1].last
    return out


def room_for(graph, node_id, width, height, fps, memory, say, then="So fewer scenes are made together."):
    """room() for grouped(): what the time estimate says about the sampler behind this node. What cannot be told counts as enough, then the sampler decides.
    memory: seconds that a later scene sees of the one before, as seconds of its own size."""
    known = {}

    def room(seconds, later):
        long = seconds + TAIL + (memory if later else 0)
        if long not in known:
            known[long] = True
            try:
                from .. import nodes_estimate
                with nodes_estimate._lock:                            # the page can ask at the same moment
                    a = nodes_estimate.answer(graph, {"clip": dict(width=width, height=height, fps=fps, seconds=long)}, me=node_id)
                if a["sampler"] and a["tried"] and not a["tried"]["fits"] and not a["tried"].get("wrong"):
                    if all(known.values()):
                        say(f"By our calculation {seconds:g} s in one pass at {width} x {height} need more memory than there is. {then}")
                    known[long] = False
            except Exception as e:
                log.debug("Scenes: no estimate for %g s: %s", seconds, e)
        return known[long]
    return room


def begins(scene, first, start):
    """start for fits(): with the picture that this scene begins with. first: it is the first one, which can have first_frame."""
    return [*start[:3], scene.picture or (start[3] if first else ""), *start[4:]]


def fits(take, scene, before, start):
    """Was this take made for this scene, after the take named before? start: size, frames per second and first picture, which count where nothing comes before."""
    return take["after"] == before and take["seconds"] == scene.seconds and take.get("ending", False) == scene.ending and take["asked"] == scene.seed and (before != "" or take["start"] == start) and " ".join(take["text"].split()) == " ".join(scene.text.split())     # the texts last: grouped() asks this very often


def chosen(scenes, takes, start, tell=None):
    """The takes that make the clip, from the first scene on up to the first one that is missing. tell: hears what is done otherwise than asked."""
    found = []
    for i, scene in enumerate(scenes):
        before = found[-1]["id"] if i and not scene.cut else ""
        one = None
        if scene.take:
            one = next((t for t in takes if (t["scene"], t.get("last", t["scene"]), t["take"]) == (scene.first, scene.last, scene.take)), None)
            if one is None:
                (tell or changed)(f"{scene.name}: there is no take {scene.take}. The newest one is used.")
        if one is None:
            one = next((t for t in reversed(takes) if fits(t, scene, before, begins(scene, not i, start))), None)
        if one is None:
            break
        found.append(one)
    return found


def outdated(scenes, takes, found):
    """Numbers of the scenes that were made once, but not for the scenes as they are now."""
    return [s.first for s in scenes[len(found):] if any(t["scene"] == s.first for t in takes)]


def choose(scenes, takes, start, run=NEXT, scene=0, tell=None):
    """(place of the scene to make, from 1 on, the takes before it). None: all are there. scene: its number in the text field; those made together are made again together."""
    found = chosen(scenes, takes, start, tell)
    if run != AGAIN or not found and not scene:
        return (len(found) + 1 if len(found) < len(scenes) else None), found
    if scene > scenes[-1].last:
        (tell or changed)(f"scene: {scenes[-1].last} instead of {scene}, because there {'is only 1 scene' if scenes[-1].last == 1 else f'are only {scenes[-1].last} scenes'}.")
        scene = scenes[-1].last
    n = next(i for i, s in enumerate(scenes, 1) if s.last >= scene) if scene else len(found)
    if n > len(found) + 1:
        n = len(found) + 1
        (tell or changed)(f"scene: {scenes[n - 1].first} instead of {scene}, which goes on where the one before ends. Scene {scenes[n - 1].first} is not there yet.")
    return n, found[:n - 1]


def seed_of(scene, takes, first_seed, before=""):
    """The first take gets first_seed, plus 1 for every scene before it. Every further one of the same scene after the same take gets a seed that it has not had. A take that was ended early leaves its seed: the next one is the same take in full, from the finished steps on."""
    same = lambda text: " ".join(text.split())
    base, had = (first_seed + scene.first - 1 if scene.seed is None else scene.seed), {t["seed"] for t in takes if not t.get("early") and (t["scene"], t["after"], t["seconds"], same(t["text"])) == (scene.first, before, scene.seconds, same(scene.text))}
    return next(s for s in ((base + RETAKE * i) % 2 ** 64 for i in range(len(had) + 1)) if s not in had)


# ---- the folder

class Project:
    def __init__(self, name):
        import folder_paths
        self.name = re.sub(r"[^\w\-. ]", "_", str(name)).strip(" .")[:80] or "scenes"
        self.sub = f"{FOLDER}/{self.name}"
        self.folder = os.path.join(folder_paths.get_output_directory(), FOLDER, self.name)
        self.file, self.takes, self.movies = os.path.join(self.folder, "scenes.json"), [], {}
        self.stills = []
        if os.path.exists(self.file):
            with open(self.file, encoding="utf-8") as f:
                about = json.load(f)
            self.takes, self.movies = [t for t in about["takes"] if os.path.exists(self.path(t, ".mp4"))], about["movies"]        # a take whose clip was deleted is gone
            self.stills = [s for s in about.get("stills", ()) if os.path.exists(self.still(s))]

    def path(self, take, end):
        return os.path.join(self.folder, "scenes", take["file"] + end)

    def still(self, one):
        return os.path.join(self.folder, "stills", one["file"])

    def write(self):
        os.makedirs(os.path.join(self.folder, "scenes"), exist_ok=True)
        with open(self.file + ".new", "w", encoding="utf-8") as f:
            json.dump(dict(takes=self.takes, movies=self.movies, **({"stills": self.stills} if self.stills else {})), f, indent=1, ensure_ascii=False)
        system.replace(self.file + ".new", self.file)

    def state(self):
        return hashlib.sha256(json.dumps([self.takes, self.movies, self.stills]).encode()).hexdigest()

    def movie(self, found, metadata=None):
        """Name of the MP4 of these takes, joined if it isn't there yet."""
        key = " ".join(t["id"] for t in found)
        name = self.movies.get(key)
        if not name or not os.path.exists(os.path.join(self.folder, name)):
            n = 1 + max((int(hit[1]) for f in os.listdir(self.folder) if (hit := re.search(r"_(\d{5})\.mp4$", f))), default=0)
            name = f"{self.name}_{n:05}.mp4"
            join([self.path(t, ".mp4") for t in found], one_sound([read_wave(self.path(t, ".wav")) for t in found], [t["frames"] for t in found], found[0]["fps"]), os.path.join(self.folder, name), found[0]["fps"], metadata)
            self.movies[key] = name
            self.write()
        return name


def shown(project, name):
    return {"images": [{"filename": name, "subfolder": project.sub, "type": "output"}], "animated": (True,)}


# ---- files

def rate_of(fps):
    return Fraction(fps).limit_denominator(1001)


def write_wave(path, sound, rate):
    with wave.open(path, "wb") as f:
        f.setnchannels(sound.shape[0]), f.setsampwidth(2), f.setframerate(int(rate))
        f.writeframes(sound.clamp(-1, 1).mul(32767).round().short().T.contiguous().numpy().astype("<i2").tobytes())


def read_wave(path):
    import numpy as np
    with wave.open(path, "rb") as f:
        return torch.from_numpy(np.frombuffer(f.readframes(f.getnframes()), "<i2").reshape(-1, f.getnchannels()).T.astype("float32") / 32767), f.getframerate()


def one_sound(parts, frames, fps):
    """The sounds of the scenes as one: each begins exactly with its first picture. (wave [channels, samples], rate)"""
    if len({r for _, r in parts}) > 1:                               # behind the end of guide_audio the model makes the sound, at a rate of its own
        most = max(r for _, r in parts)
        parts = [(_resample(one, r, most), most) for one, r in parts]
    rate, at = parts[0][1], [round(sum(frames[:i]) / fps * parts[0][1]) for i in range(len(frames) + 1)]
    out = torch.zeros(parts[0][0].shape[0], at[-1])
    for i, (one, _) in enumerate(parts):
        a, n = at[i], min(at[i + 1] - at[i], one.shape[-1])
        out[:, a:a + n] = one[:, :n]
        if 0 < n < at[i + 1] - a:                                    # a sample short after rounding
            out[:, a + n:at[i + 1]] = one[:, n - 1:n]
        if i and n > 1:                                              # the wave goes on from the last value: no click
            soft = min(round(SOFT * rate), n)
            out[:, a:a + soft] += (out[:, a - 1:a] - out[:, a:a + 1]) * (torch.linspace(0, torch.pi, soft).cos() + 1) / 2
    return out, rate


def _sound_packets(stream, sound, rate):
    import av
    import numpy as np
    from itertools import chain
    frames = []
    for i in range(0, sound.shape[-1], 1024):
        frame = av.AudioFrame.from_ndarray(np.ascontiguousarray(sound[:, i:i + 1024].numpy()), format="fltp", layout="stereo" if len(sound) == 2 else "mono")
        frame.sample_rate, frame.pts = int(rate), i
        frames.append(frame)
    return list(chain.from_iterable(stream.encode(f) for f in [*frames, None]))


def _open(path, metadata=None):
    import av
    out = av.open(path, "w", format="mp4", options={"movflags": "use_metadata_tags+faststart"})
    for key, value in (metadata or {}).items():
        out.metadata[key] = value if isinstance(value, str) else json.dumps(value)
    return out


def write_clip(path, images, sound, rate, fps):
    """One scene as an MP4. All scenes are coded in the same way, so join() can put them behind each other without coding them again."""
    import av
    with _open(path) as out:
        video, heard = out.add_stream("libx264", rate=rate_of(fps)), out.add_stream("aac", rate=int(rate))
        video.height, video.width, video.pix_fmt = images.shape[1] // 2 * 2, images.shape[2] // 2 * 2, "yuv420p"
        video.options = {"crf": "14", "preset": "medium", "x264-params": "colorprim=bt709:transfer=bt709:colormatrix=bt709:open-gop=0"}
        heard.bit_rate = 192000
        for packet in _sound_packets(heard, sound, rate):
            out.mux(packet)
        for image in images:
            picture = av.VideoFrame.from_ndarray(bytes_of(image[:video.height, :video.width]), format="rgb24").reformat(format="yuv420p", dst_colorspace="ITU709", dst_color_range="MPEG")
            for packet in video.encode(picture):
                out.mux(packet)
        for packet in video.encode():
            out.mux(packet)


def bytes_of(image):
    import numpy as np
    return np.ascontiguousarray(image[..., :3].float().clamp(0, 1).mul(255).round().byte().cpu().numpy())


def join(files, sound, path, fps, metadata=None):
    """The MP4s of the scenes, one behind the other: their pictures are copied as they are, the sound is coded once, as a whole."""
    import av
    wave_, rate = sound
    part = path + ".part"
    with _open(part, metadata) as out:
        video, packets, start = None, [], 0
        for file in files:
            with av.open(file) as one:
                source = one.streams.video[0]
                if video is None:
                    video = out.add_stream_from_template(source) if hasattr(out, "add_stream_from_template") else out.add_stream(template=source)
                    size = (source.width, source.height)
                    heard = out.add_stream("aac", rate=int(rate))
                    heard.bit_rate = 192000
                if (source.width, source.height) != size:
                    raise SetupError(f"The scenes have different sizes: {size[0]} x {size[1]} and {source.width} x {source.height}. Make them again with the same width and height.")
                count, shift = 0, round(start / rate_of(fps) / source.time_base)
                for packet in one.demux(source):
                    if packet.dts is not None:
                        packet.pts, packet.dts, packet.stream = packet.pts + shift, packet.dts + shift, video
                        packets.append(packet)
                        count += 1
                start += count
        packets += _sound_packets(heard, wave_, rate)
        for packet in sorted(packets, key=lambda p: p.dts * p.time_base):
            out.mux(packet)
    system.replace(part, path)


def write_end(path, images, sound, rate, fps):
    """The last seconds without any loss: from here the next scene goes on."""
    import av
    import numpy as np
    with av.open(path, "w", format="matroska") as out:
        video, heard = out.add_stream("ffv1", rate=rate_of(fps)), out.add_stream("pcm_f32le", rate=int(rate))
        video.height, video.width, video.pix_fmt = images.shape[1], images.shape[2], "bgr0"
        heard.layout = "stereo" if len(sound) == 2 else "mono"
        for image in images:
            for packet in video.encode(av.VideoFrame.from_ndarray(bytes_of(image), format="rgb24").reformat(format="bgr0")):
                out.mux(packet)
        for i in range(0, sound.shape[-1], 4096):
            frame = av.AudioFrame.from_ndarray(np.ascontiguousarray(sound[:, i:i + 4096].T.reshape(1, -1).numpy()), format="flt", layout=heard.layout.name)
            frame.sample_rate, frame.pts = int(rate), i
            for packet in heard.encode(frame):
                out.mux(packet)
        for stream in (video, heard):
            for packet in stream.encode(None):
                out.mux(packet)


def read_end(path, fps):
    from comfy_api.latest import InputImpl

    class End(InputImpl.VideoFromFile):
        def get_frame_rate(self):                                    # the file rounds it
            return rate_of(fps)

        def _decode_frames(self, box, video, track, heard, *more):    # read by continued.pieces(). ComfyUI's own way is off by up to one step of 255
            for frame in box.decode(*(x for x in (video, track) if x is not None)):
                if hasattr(frame, "samples"):
                    heard.append(frame.to_ndarray().reshape(-1, track.channels).T)
                else:
                    yield frame.to_ndarray(format="rgb24")

    return End(path)


def go_on():
    """Puts the running workflow into ComfyUI's queue once more. Without a browser too."""
    from server import PromptServer
    server = PromptServer.instance
    running = list(server.prompt_queue.currently_running.values())
    if not running or running[0][1] in _queued:
        return False
    _queued[:] = [*_queued[-50:], running[0][1]]
    server.number += 1
    server.prompt_queue.put((server.number - 1, str(uuid.uuid4()), copy.deepcopy(running[0][2]), dict(running[0][3]), *running[0][4:]))
    return True


_queued = []                                                         # runs that have already called the next one: a batch is saved clip by clip


# ---- for the page: how far each scene is

_making = {}                                                         # folder of a clip -> ("clip" or "still", numbers of the scenes that its run makes)


def running(name):
    """What is being made now of this clip: ("clip" or "still", numbers of the scenes)"""
    from server import PromptServer
    if name in _making:
        for item in list(PromptServer.instance.prompt_queue.currently_running.values()):
            for node in item[2].values():
                called = (node.get("inputs") or {}).get("name") if node.get("class_type") == "MAGI2HomeScenes" else None
                if called is not None and (not isinstance(called, str) or Project(called).name == name):
                    return _making.get(name) or ("", ())                         # it may be finished in this moment
        _making.pop(name, None)                                      # it was stopped
    return "", ()


def progress(values):
    """What the page shows beside each scene of the text: [{state, take, still: stills.shown(), who: the people whose look it gets}]. done, running, next, outdated: made for another text, length or scene before. "": not made yet"""
    project = Project(values.get("name") or "scenes")
    start = [int(values["width"]) // 16 * 16, int(values["height"]) // 16 * 16, float(values["fps"]), ""]
    if values.get("picture"):                                        # the page doesn't know which one it was
        start[3] = next((t["start"][3] for t in reversed(project.takes) if t["scene"] == 1 and t["start"][:3] == start[:3]), "")
    if values.get("sound"):
        start += next((t["start"][4:] for t in reversed(project.takes) if t["start"][:3] == start[:3]), [])
    quiet, always, wanted, first = lambda text: None, Always(values.get("every_scene"), values.get("people")), values.get("stills_first") is True or values.get("run") == STILL, bool(values.get("picture"))
    some = bool(always.people)
    always = always.of(one_by_one(values["scenes"], 1.))
    pictures = lambda some: stills.given(some, project, always, *start[:2], wanted, first, quiet)
    scenes = parse(values["scenes"], float(values["seconds"]), always, float(values.get("together") or 0), project.takes, start, pictures=pictures)
    singles = pictures(one_by_one(values["scenes"], float(values["seconds"])))
    found, (kind, now) = chosen(scenes, project.takes, start, quiet), running(project.name)
    again, scene = values.get("run") == STILL, int(values.get("scene") or 0)
    todo = [s.first for s in stills.each(stills.to_make(singles, again, scene, first, quiet), int(values.get("stills_each") or 1), again, scene)]
    n, _ = choose(scenes, project.takes, start, values.get("run", NEXT), int(values.get("scene") or 0), quiet)
    n = None if todo else n                                          # the next Run makes stills
    late, out = set(outdated(scenes, project.takes, found)), []
    for i, one in enumerate(scenes):
        state = "running" if kind == "clip" and any(one.first <= x <= one.last for x in now) else "next" if n == i + 1 else "done" if i < len(found) else "outdated" if one.first in late else ""
        out += [dict(state=state, take=found[i]["take"] if i < len(found) else 0)] * (one.last - one.first + 1)
    out = [{**x, "still": seen} if (seen := stills.shown(project, one, always, *start[:2], wanted, now if kind == "still" else ())) else x for x, one in zip(out, singles)]
    out = [{**x, "who": [names[0] for names, _ in who([one], always)]} for x, one in zip(out, singles)] if some else out
    return [{**x, "make_still": todo.count(one.first)} if one.first in todo else x for x, one in zip(out, singles)]


def routes(server):
    from aiohttp import web

    @server.routes.post("/magi2_home/scenes")
    async def look(request):
        try:
            values = await request.json()
            return web.json_response({"scenes": progress(values), "unnamed": Always("", values.get("people")).unnamed(one_by_one(values["scenes"], 1.))})
        except SetupError as e:
            return web.json_response({"wrong": str(e)})
        except (KeyError, TypeError, ValueError, OSError) as e:
            return web.json_response({"wrong": repr(e)}, status=400)


# ---- the nodes

class MAGI2HomeScenes:
    CATEGORY = "MAGI-2 Home"
    RETURN_TYPES = ("STRING", "LATENT", "INT", "MAGI2_SCENE")
    RETURN_NAMES = ("prompt", "latent", "seed", "scene")
    OUTPUT_TOOLTIPS = ("For prompt of 'MAGI-2 Home Text Encode'.", "For latent_image of the sampler.", "For seed of the sampler. 'scene again' gives another one.", "For 'MAGI-2 Home Save Scene'.")
    FUNCTION = "make"
    DESCRIPTION = "Makes a film scene by scene: every Run makes the next one, which goes on where the last one ends."

    @classmethod
    def INPUT_TYPES(cls):
        from .official import MAGI2HomeEmptyLatent
        from .continued import MAGI2HomeContinue
        sizes, more = (c.INPUT_TYPES()["required"] for c in (MAGI2HomeEmptyLatent, MAGI2HomeContinue))
        return {"required": {
            "scenes": ("STRING", {"multiline": True, "default": "", "tooltip": "What happens in each scene, with a line --- between two. What is the same in all of them goes into every_scene, how people look into people. A scene can begin with lines such as seconds: 8, seed: 7, take: 1 or cut: yes."}),
            "name": ("STRING", {"default": "scenes", "tooltip": "The folder in output/magi2_scenes. Another name begins a new film."}),
            "run": (list(RUNS), {"tooltip": "What Run makes. next scene: the first one that is missing, or whose prompt, length or seed changed. scene again: one scene once more, with another seed; the next Runs then make the ones after it again too. all scenes: all that are missing, without stopping. still again: more stills of one scene."}),
            "scene": ("INT", {"default": 0, "min": 0, "max": 10000, "tooltip": "For 'scene again' and 'still again': which one. 0: the last one made, or the stills of all scenes."}),
            "width": sizes["width"], "height": sizes["height"],
            "seconds": ("FLOAT", {"default": 5.0, "min": 0.1, "max": 3600.0, "step": 0.1, "tooltip": "Length of a scene that has no 'seconds:' of its own."}),
            "vae": ("VAE", {"tooltip": "The Wan 2.2 VAE: wan2.2_vae.safetensors."}),
            "every_scene": ("STRING", {"multiline": True, "default": "", "placeholder": "What is the same in every scene: the place, the light, the style", "tooltip": "Stands before the prompt of every scene."}),
            "first_seed": ("INT", {"default": 42, "min": 0, "max": 0xffffffffffffffff, "advanced": True, "tooltip": "Seed of the first scene. The second one gets the next number, and so on."}),
            "fps": (sizes["fps"][0], {**sizes["fps"][1], "advanced": True}),
            "memory_seconds": (more["memory_seconds"][0], {**more["memory_seconds"][1], "tooltip": "How many more seconds of the film so far the model hears, so that a voice changes less. memory_scale says whether it also sees them. 0: none. More takes longer."}),
            "memory_scale": (more["memory_scale"][0], {**more["memory_scale"][1], "default": UNSEEN, "tooltip": "For memory_seconds: how large the model sees those seconds. 0.05: it only hears them. 0.5: half the width and height, for people or things that come back after a while."}),
            "seen_seconds": (more["seen_seconds"][0], {**more["seen_seconds"][1], "default": 1., "tooltip": "How many seconds of the scene before the model sees and hears at full size. 1: movement goes on at the same speed. 0: only the last picture. More takes longer."}),          # 5 seconds at half size and 0 at full size slowed the movement down where the scene began
        }, "optional": {
            "first_frame": INPUTS["first_frame"],
            **{k: MAGI2HomeContinue.INPUT_TYPES()["optional"][k] for k in ("memory_noise", "memory_until")},
            "together": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 3600.0, "step": 1.0, "round": 0.1, "tooltip": "How many seconds of the film one Run makes. 0: one scene, so that you can look at each. 10: as many scenes as fit into 10 s, if your PC has room for that; the others come with the next Run. There is no join between them, and the weights are read only once for all, which helps with a slow SSD. They are one shot, except where a scene has 'New shot'. 'scene again' makes all of them again."}),
            "match_detail": MAGI2HomeContinue.INPUT_TYPES()["optional"]["match_detail"],
            "guide_audio": ("AUDIO", {"tooltip": "Experimental. The sound of the whole clip, for example a speech or a song: every scene gets its part of it, unchanged. After its end, the model makes the sound. 'MAGI-2 Home Talk' cuts a speech at its pauses."}),
            "stills_first": ("BOOLEAN", {"default": False, "tooltip": "Experimental. On: the first Run makes still pictures of every scene. Choose from them, then press Run for the clips. Every scene begins with its still, as a new shot."}),
            "stills_each": ("INT", {"default": 2, "min": 1, "max": 100, "advanced": True, "tooltip": "For stills_first: how many stills of each scene, to choose from. All stills of a Run share the reading from the SSD. 'still again' makes at least 4 for one scene."}),
            "still_words": ("STRING", {"default": stills.WORDS, "advanced": True, "tooltip": "For the stills: stands before the text of the scene. Empty: the text alone."}),
            "people": ("STRING", {"multiline": True, "default": "", "placeholder": "People and things that come back, one line each:\nwoman: about sixty, short grey hair, yellow raincoat\ndog: small and brown, red collar", "tooltip": "Who and what comes back, one line each: the name, a colon, how they look. Each scene gets only the lines of those that it names, so that nobody appears where they don't belong. Two names for one: woman, nurse: about sixty. For a picture from 'MAGI-2 Home References': ref_1 named [woman]: her face and hair."}),
        }, "hidden": {"node_id": "UNIQUE_ID", "graph": "PROMPT", "extra": "EXTRA_PNGINFO"}}

    @classmethod
    def IS_CHANGED(cls, name=None, **others):
        return Project(name).state() if name is not None else float("nan")

    def make(self, scenes, name, run, scene, width, height, seconds, vae, every_scene="", first_seed=42, fps=12.5, memory_seconds=5., memory_scale=.5, seen_seconds=0., first_frame=None, memory_noise=.08, memory_until=1., together=0., match_detail=0., guide_audio=None, stills_first=False, stills_each=1, still_words=stills.WORDS, people="", node_id=None, graph=None, extra=None):    # without memory_until, together and match_detail: a workflow from before 2.8.3
        from .continued import MAGI2HomeContinue
        from .official import MAGI2HomeEmptyLatent
        say, project, fps = _say(node_id), Project(name), float(fps)
        start = [width // 16 * 16, height // 16 * 16, fps, picture(first_frame), *([picture(guide_audio)] if guide_audio is not None else [])]
        notes, always = [], Always(every_scene, people)              # notes: for the sampler's report
        remark = lambda line: (say(line), notes.append(line))
        room = room_for(graph, node_id, *start[:3], memory_seconds * memory_scale ** 2, remark) if together == TOGETHER and graph else None     # another number is the user's own: it is used as typed
        wanted, first = stills_first or run == STILL, first_frame is not None
        pictures = lambda some, tell=lambda line: None: stills.given(some, project, always, *start[:2], wanted, first, tell)
        singles = one_by_one(scenes, seconds)
        if lost := always.unnamed(singles):
            remark(f"people: no scene names {', '.join(lost)}")
        always = always.of(singles)
        singles = pictures(singles, changed)
        todo = stills.to_make(singles, run == STILL, scene, first, remark) if wanted else []
        if todo:
            count, todo = len(todo), stills.each(todo, stills_each, run == STILL, scene)
            seed = stills.first_seed(todo, always, project.stills, first_seed)
            _making[project.name] = "still", [s.first for s in todo]
            texts, job = stills.job(project, todo, always, still_words, seed, *start[:2], scene if run == STILL else None)
            made = f"{len(todo)} still{'s' if len(todo) > 1 else ''}, for {todo[0].name.lower() if count == 1 else 'scenes ' + ', '.join(dict.fromkeys(str(s.first) for s in todo))}, seed {seed}"
            if not stills_first:
                notes.append("stills_first is off: the scenes don't begin with their stills yet")
            say(made + "".join(f". {x.rstrip('.')}" for x in notes))
            latent, = MAGI2HomeEmptyLatent().make(*start[:2], 0, fps, batch_size=len(todo), node_id=None)
            return texts, {**latent, NOTES: [made, *notes, *latent.get(NOTES, ())]}, seed, job
        scenes = parse(scenes, seconds, always, together, project.takes, start, room, pictures)
        n, before = choose(scenes, project.takes, start, run, scene)
        if n is None:
            from comfy_execution.graph import ExecutionBlocker
            film = project.movie(before, _metadata(graph, extra))
            say(f"All {scenes[-1].last} scenes are there: {project.sub}/{film}. For another take of one, set 'run' to '{AGAIN}'.")
            return {"ui": shown(project, film), "result": tuple(ExecutionBlocker(None) for _ in self.RETURN_TYPES)}
        _making[project.name] = "clip", range(scenes[n - 1].first, scenes[n - 1].last + 1)
        one, last = scenes[n - 1], before[-1] if before and not scenes[n - 1].cut else None
        seed = seed_of(one, project.takes, first_seed, last["id"] if last else "")
        W, H, rate = before[0]["made"] if before else start[:3]                      # all scenes of a clip have one size
        memory, overlap = one.remembers(memory_seconds), seen_seconds if one.overlap is None else one.overlap
        memory_scale = one.sees(memory_scale)
        if one.last > one.first and together != TOGETHER and graph:
            room_for(graph, node_id, W, H, rate, memory * memory_scale ** 2, remark, "Trying anyway.")(one.seconds, bool(last))
        late = [i for i in outdated(scenes, project.takes, before) if i > one.last]
        if one.last > one.first and any((t["scene"], t.get("last")) == (one.first, one.last) for t in project.takes):
            notes.append(f"{one.name} are one pass, so all of them are made again.")
        made = f"{one.name} of {scenes[-1].last}, {one.seconds:g} s, seed {seed}" + (f", goes on after take {last['take']} of scene {scenes[n - 2].last}" if last else "") + (f". Outdated: {', '.join(map(str, late))}" if late else "")
        say(made + "".join(f". {x.rstrip('.')}" for x in notes))
        notes.insert(0, f"{made}. together {together:g}")
        still = stills.path_of(project, one)
        begin = stills.read(still) if still else first_frame if n == 1 else None
        if last:
            latent, = MAGI2HomeContinue().make(read_end(project.path(last, ".end.mkv"), last["fps"]), vae, one.seconds + TAIL, seen_seconds=overlap, width=W, height=H, model_fps=rate, memory_seconds=memory, memory_scale=memory_scale, memory_noise=memory_noise, memory_until=memory_until, match_detail=match_detail, node_id=None)
        else:
            latent, = MAGI2HomeEmptyLatent().make(W, H, one.seconds + TAIL, rate, node_id=None, **({"first_frame": begin, "vae": vae} if begin is not None else {}))
        if guide_audio is not None:
            latent = with_sound(latent, guide_audio, sum(t["frames"] / t["fps"] for t in before), rate, remark)
        latent = {**latent, NOTES: [*notes, *latent.get(NOTES, ())]}
        job = dict(project=project.name, scenes=scenes, start=start, number=n, seed=seed, after=last["id"] if last else "", before=[t["id"] for t in before], old=last["end"] if last else 0,
                   made=[W, H, rate], fps=last["fps"] if last else rate, film=before[0]["fps"] if before else None, keep=max([memory_seconds + seen_seconds, *(s.remembers(memory_seconds) + (s.overlap if s.overlap is not None else seen_seconds) for s in scenes)]) + SPARE, all=run == ALL, again=scene if run == AGAIN else None)
        return Timed(one.text, one.seconds), latent, seed, job


def with_sound(latent, sound, at, fps, say):
    """The latent of a scene with its part of the user's sound in it. at: second of that sound at which the scene begins. A scene that goes on also hears what belongs to the old pictures it starts with."""
    from comfy.nested_tensor import NestedTensor
    own, rate = latent.get(OWN), int(sound["sample_rate"])
    given = own.given / own.model_fps if own is not None else latent.get("magi2_lead", 0) / fps
    seconds = (4 * latent["samples"].unbind()[0].shape[2] - 3) / fps - given      # with the frames that Decode cuts off
    front = max(0., given - at)                                      # seconds before the sound begins
    part = sound["waveform"][:1, :, round(max(0., at - given) * rate):round((at + seconds) * rate)]
    if part.shape[-1] < .1 * rate:
        say(f"guide_audio ends at {sound['waveform'].shape[-1] / rate:.1f} s, before this scene. The model makes its sound.")
        return latent
    new = guide({"waveform": part, "sample_rate": rate}, given + seconds, lambda line: None, front)
    video, voice = latent["samples"].unbind()
    masks = latent["noise_mask"].unbind() if "noise_mask" in latent else [torch.ones_like(x[:, :1]) for x in (video, voice)]
    voice, mask = voice.clone(), torch.ones_like(masks[1])
    tokens = new.latent[:voice.shape[2]]
    voice[:, :, :len(tokens)], mask[:, :, :len(tokens)] = tokens.T, 0
    new = new if own is None else replace(own, wave=new.wave, rate=new.rate, before=new.before, latent=new.latent)
    return {**latent, "samples": NestedTensor([video, voice]), "noise_mask": NestedTensor([masks[0], mask]), OWN: new}


def rate_in(count, seconds, expected):
    """Frames per second of pictures that last as long as their sound"""
    times = count / expected / max(seconds, 1e-6)
    return expected if abs(times - 1) < .03 else expected * round(times) if times > 1 and abs(times - round(times)) < .03 * times else round(count / max(seconds, 1e-6), 3)


def picture(frame):
    """What tells one first picture from another"""
    if frame is None:
        return ""
    if not isinstance(frame, torch.Tensor):                          # also a sound: its waveform
        frame = next((v for v in (frame.values() if isinstance(frame, dict) else frame if isinstance(frame, (list, tuple)) else ()) if isinstance(v, torch.Tensor)), torch.zeros(1))
    return hashlib.sha256(frame.detach().float().cpu().contiguous().numpy().tobytes()).hexdigest()[:16]


def _metadata(graph, extra):
    from comfy.cli_args import args
    from .media_files import shared
    graph, extra = shared(graph, extra)
    return {} if args.disable_metadata else {**({"prompt": graph} if graph else {}), **(extra or {})}


class MAGI2HomeSaveScene:
    CATEGORY = "MAGI-2 Home"
    RETURN_TYPES = ("VIDEO",)
    RETURN_NAMES = ("video",)
    OUTPUT_TOOLTIPS = ("The film so far.",)
    FUNCTION, OUTPUT_NODE = "save", True
    DESCRIPTION = "Saves the scene in output/magi2_scenes and shows the film so far."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "scene": ("MAGI2_SCENE", {"tooltip": "From 'MAGI-2 Home Scenes'."}),
            "images": ("IMAGE", {"tooltip": "From 'MAGI-2 Home Decode'."}), "audio": ("AUDIO", {"tooltip": "From 'MAGI-2 Home Decode'."}),
        }, "optional": {
            "samples": ("MAGI2_SAMPLES,LATENT", {"tooltip": "From the sampler. Also saves the scene undecoded, so that you can decode it again later."}),
        }, "hidden": {"node_id": "UNIQUE_ID", "graph": "PROMPT", "extra": "EXTRA_PNGINFO"}}

    def save(self, scene, images, audio, samples=None, node_id=None, graph=None, extra=None):
        from comfy_api.latest import InputImpl
        from .continued import at_rate
        say, job, project = _say(node_id), scene, Project(scene["project"])
        if "stills" in job:
            result = stills.save(project, job, images, _metadata(graph, extra), say)
            if result["ui"]["images"]:
                _making.pop(project.name, None)
            return result
        n, one = job["number"], job["scenes"][job["number"] - 1]
        rate, heard = int(audio["sample_rate"]), audio["waveform"][0].float().cpu()
        real = rate_in(len(images), heard.shape[-1] / rate, job["fps"])                              # the Refiner doubles it
        fps = job["film"] or real
        if abs(real - fps) > 1e-3:
            images = images[at_rate(len(images), real, fps)]
        if len(images) <= job["old"]:
            raise SetupError("The new scene is missing in these pictures. Use 'MAGI-2 Home Decode' with drop_last_frames on.")
        images = images[:job["old"] + max(1, math.ceil((one.seconds + TAIL * one.ending) * fps - 1e-6))]                   # without the TAIL
        new = images[job["old"]:]
        heard = torch.nn.functional.pad(heard, (0, max(0, round(len(images) / fps * rate) - heard.shape[-1])))
        number = 1 + max((t["take"] for t in project.takes if t["scene"] == one.first), default=0)
        os.makedirs(os.path.join(project.folder, "scenes"), exist_ok=True)
        ended = early.before(graph, ((graph or {}).get(str(node_id)) or {}).get("inputs", {}).get("images"))
        file = lambda: f"scene_{one.first:02}{f'_to_{one.last:02}' if one.last > one.first else ''}_take_{number}{early.ENDED.format(*ended) if ended else ''}"
        while os.path.exists(os.path.join(project.folder, "scenes", file() + ".wav")):                                 # of a take whose clip was deleted
            number += 1
        end = min(len(images), round(job["keep"] * fps) + 1)
        take = dict(id=uuid.uuid4().hex[:12], scene=one.first, last=one.last, take=number, file=file(), text=one.text, seconds=one.seconds, seed=job["seed"], asked=one.seed, after=job["after"],
                    start=begins(one, n == 1, job["start"]), frames=len(new), fps=fps, made=job["made"], width=images.shape[2], height=images.shape[1], end=end, **({"early": ended[0]} if ended else {}), **({"ending": True} if one.ending else {}))
        write_wave(project.path(take, ".wav"), heard[:, round(job["old"] / fps * rate):round(len(images) / fps * rate)], rate)
        write_end(project.path(take, ".end.mkv"), images[-end:], heard[:, round((len(images) - end) / fps * rate):round(len(images) / fps * rate)], rate, fps)
        if samples is not None:
            keep_latents(samples, project.path(take, ".latent"))
        write_clip(project.path(take, ".mp4"), new, heard[:, round(job["old"] / fps * rate):round(len(images) / fps * rate)], rate, fps)
        project.takes.append(take)
        project.write()
        _making.pop(project.name, None)
        by_id = {t["id"]: t for t in project.takes}
        if all(i in by_id for i in job["before"]):
            film = project.movie([*(by_id[i] for i in job["before"]), take], _metadata(graph, extra))
        else:                                                        # somebody deleted a scene during the run
            film = project.movie([take], _metadata(graph, extra))
        left = len(job["scenes"]) - len(chosen(job["scenes"], project.takes, job["start"]))
        jump = f" Scene {one.first} begins with another shot: '{AGAIN}' makes it with another seed." if cuts.another_shot(images[max(0, job["old"] - 2):job["old"]], new) is not None else ""
        going = left and job["all"] and go_on()
        say(f"{one.name}, take {number}: {len(new) / fps:.2f} s, seed {job['seed']}. " + (f"The next one follows, {left} to go." if going else f"{left} to go: press Run, or set 'run' to '{AGAIN}' for another take." if left else "All scenes are there.") + jump + f" {project.sub}/{film}")
        seen = shown(project, film) if job["again"] is None else {**shown(project, film), "scene_again": [job["again"]]}     # the page then goes back to 'next scene'
        return {"ui": seen, "result": (InputImpl.VideoFromFile(os.path.join(project.folder, film)),)}


def keep_latents(samples, path):
    """The new part of a take as a file that 'MAGI-2 Home Load Latent' can read once it lies in output/latents."""
    from .alisson import Samples
    from . import rescue
    try:
        video, sound, fps, stats = one = _samples(samples)[0]
        system.replace(rescue.save(Samples.of(video, sound, fps, stats, still=one.still, lead=one.lead)), path)
    except Exception as e:                                           # the clip itself is there
        log.warning("Scenes: the latents could not be kept: %s", e)


NODE_CLASS_MAPPINGS = {"MAGI2HomeScenes": MAGI2HomeScenes, "MAGI2HomeSaveScene": MAGI2HomeSaveScene}
NODE_DISPLAY_NAME_MAPPINGS = {"MAGI2HomeScenes": "MAGI-2 Home Scenes", "MAGI2HomeSaveScene": "MAGI-2 Home Save Scene"}
