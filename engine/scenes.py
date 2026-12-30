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

from .inputs import INPUTS, NOTES
from .settings import SetupError
from ..nodes import _samples, _say
from .settings import changed

log = logging.getLogger("MAGI-2 Home")
FOLDER = "magi2_scenes"
NEXT, AGAIN, ALL = RUNS = "next scene", "scene again", "all scenes"
HEADER = re.compile(r"\s*(seconds|seed|take|cut|memory(?:_seconds)?|overlap|seen_seconds)\s*[:=]\s*([^\s,;]+)\s*[,;]?\s*", re.I)
YES, NO = ("yes", "true", "on", "1"), ("no", "false", "off", "0")
NAMES = {"memory_seconds": "memory", "seen_seconds": "overlap"}
RETAKE = 1000                                                        # how much the seed grows from take to take: the scenes themselves are 1 apart
SPARE = 1.                                                           # seconds more than asked for that lie ready for the next scene
TAIL = .24                                                           # seconds made in addition and cut off: at the end of a clip, the model lets the sound die away and the movement stop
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
    first: int = field(default=1, compare=False)                     # its number in the text field, and that of the last one if several are made together
    last: int = field(default=1, compare=False)

    @property
    def name(self):
        return f"Scene {self.first}" if self.first == self.last else f"Scenes {self.first} to {self.last}"


def together_as(parts, always=""):
    """Several scenes as one prompt for one pass. parts: [Scene]. Those with 'cut: yes' begin a new shot, the others go on in the same one."""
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


def parse(text, seconds=5., always="", together=0., takes=(), start=None, room=None):
    """The text field -> [Scene]. A line of three or more dashes lies between two scenes. A scene can begin with lines such as 'seconds: 5' or 'seconds: 5, seed: 7'.
    together: neighbours that last no longer than this in all become one Scene, made in one pass. One with a seed or a take of its own begins anew.
    takes, start: what is there already, as for chosen(). It stays as it was made, alone or together, whatever together says now.
    room: room(seconds, whether a scene comes before) -> whether the card and the RAM are enough for that in one pass."""
    scenes = []
    for number, part in enumerate((p for p in re.split(r"(?m)^[ \t]*-{3,}[ \t]*$", text.replace("\r\n", "\n")) if p.strip()), 1):
        lines, known = part.strip().split("\n"), {}
        while lines:
            line, found = lines[0], []
            while line.strip() and (hit := HEADER.match(line)):
                found.append((hit[1].lower(), hit[2]))
                line = line[hit.end():]
            if line.strip() or not found and lines[0].strip() or any(name == "cut" and value.lower() not in YES + NO for name, value in found):       # a sentence: here the prompt begins
                break
            for name, value in found:
                name = NAMES.get(name, name)
                try:
                    known[name] = value.lower() in YES if name == "cut" else int(value) if name in ("seed", "take") else float(value.rstrip("s"))
                except ValueError:
                    raise SetupError(f"Scene {number}: '{name}: {value}' is not a number. Write it like '{name}: 5'.") from None
                if name != "cut" and not known[name] >= 0 or name == "seconds" and not known[name]:
                    raise SetupError(f"Scene {number}: '{name}: {value}' is too small. {'Write more than 0' if name == 'seconds' else 'Write 0 or more'}.")
            del lines[0]
        prompt = "\n".join(lines).strip()
        if not prompt:
            raise SetupError(f"Scene {number} has no prompt.")
        scenes.append(Scene(prompt, known.pop("seconds", float(seconds)), **known, first=number, last=number))
    if not scenes:
        raise SetupError("Write at least one scene. A line --- begins the next one.")
    return grouped(scenes, always.strip(), together, takes, start, room)


def grouped(scenes, always, together, takes, start, room=None):
    """[Scene] one by one -> [Scene] as they are made: first those that are there, as their takes were made, then the others, as many together as fit."""
    out, ways, last = [], {}, None                                   # last: the id of the take before. None: it is not there yet
    for i, one in enumerate(scenes):                                 # every scene alone, and with those after it
        n = next((j for j in range(i + 1, len(scenes)) if scenes[j].seed is not None or scenes[j].take is not None), len(scenes))
        ends = {t.get("last", t["scene"]) for t in takes if t["scene"] == one.first}
        ways[i] = [replace(one, text=together_as(scenes[i:j], always), seconds=sum(x.seconds for x in scenes[i:j]), last=scenes[j - 1].last) for j in range(i + 1, n + 1) if j in ends]

    def there(i, before):
        """(how the scene was made, its take), as chosen() takes it"""
        if scenes[i].take:
            return next(((w, t) for t in takes for w in ways[i] if (t["scene"], t.get("last", t["scene"]), t["take"]) == (w.first, w.last, w.take)), None)
        return next(((w, t) for t in reversed(takes) for w in ways[i] if fits(t, w, before, start if not i else [*start[:3], ""])), None)

    i = 0
    while i < len(scenes):
        before = "" if not i or scenes[i].cut else last
        found = there(i, before) if before is not None else None
        if found:
            out.append(found[0])
            last = found[1]["id"]
        else:
            j, long, last = i + 1, scenes[i].seconds, None
            while j < len(scenes) and scenes[j].seed is None and scenes[j].take is None and long + scenes[j].seconds <= together + 1e-6 and not (scenes[j].cut and there(j, "")) \
                    and (room is None or room(long + scenes[j].seconds, i > 0 and not scenes[i].cut)):
                long, j = long + scenes[j].seconds, j + 1
            out.append(replace(scenes[i], text=together_as(scenes[i:j], always), seconds=sum(x.seconds for x in scenes[i:j]), last=scenes[j - 1].last))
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


def fits(take, scene, before, start):
    """Was this take made for this scene, after the take named before? start: size, frames per second and first picture, which count where nothing comes before."""
    return take["after"] == before and take["seconds"] == scene.seconds and take["asked"] == scene.seed and (before != "" or take["start"] == start) and " ".join(take["text"].split()) == " ".join(scene.text.split())     # the texts last: grouped() asks this very often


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
            one = next((t for t in reversed(takes) if fits(t, scene, before, start if not i else [*start[:3], ""])), None)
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
    """The first take gets first_seed, plus 1 for every scene before it. Every further one of the same scene after the same take gets a seed that it has not had."""
    same = lambda text: " ".join(text.split())
    base, had = (first_seed + scene.first - 1 if scene.seed is None else scene.seed), {t["seed"] for t in takes if (t["scene"], t["after"], t["seconds"], same(t["text"])) == (scene.first, before, scene.seconds, same(scene.text))}
    return next(s for s in ((base + RETAKE * i) % 2 ** 64 for i in range(len(had) + 1)) if s not in had)


# ---- the folder

class Project:
    def __init__(self, name):
        import folder_paths
        self.name = re.sub(r"[^\w\-. ]", "_", str(name)).strip(" .")[:80] or "scenes"
        self.sub = f"{FOLDER}/{self.name}"
        self.folder = os.path.join(folder_paths.get_output_directory(), FOLDER, self.name)
        self.file, self.takes, self.movies = os.path.join(self.folder, "scenes.json"), [], {}
        if os.path.exists(self.file):
            with open(self.file, encoding="utf-8") as f:
                about = json.load(f)
            self.takes, self.movies = [t for t in about["takes"] if os.path.exists(self.path(t, ".mp4"))], about["movies"]        # a take whose clip was deleted is gone

    def path(self, take, end):
        return os.path.join(self.folder, "scenes", take["file"] + end)

    def write(self):
        os.makedirs(os.path.join(self.folder, "scenes"), exist_ok=True)
        with open(self.file + ".new", "w", encoding="utf-8") as f:
            json.dump(dict(takes=self.takes, movies=self.movies), f, indent=1, ensure_ascii=False)
        os.replace(self.file + ".new", self.file)

    def state(self):
        return hashlib.sha256(json.dumps([self.takes, self.movies]).encode()).hexdigest()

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
    os.replace(part, path)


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

_making = {}                                                         # folder of a clip -> number of the first and the last scene that its run makes


def running(name):
    """(first, last) of the scenes of this clip that are being made now, or None"""
    from server import PromptServer
    if name in _making:
        for item in list(PromptServer.instance.prompt_queue.currently_running.values()):
            for node in item[2].values():
                called = (node.get("inputs") or {}).get("name") if node.get("class_type") == "MAGI2HomeScenes" else None
                if called is not None and (not isinstance(called, str) or Project(called).name == name):
                    return _making.get(name)                         # it may be finished in this moment
        _making.pop(name, None)                                      # it was stopped


def progress(values):
    """What the page shows beside each scene of the text: [{state, take}]. done, running, next, outdated: made for another text, length or scene before. "": not made yet"""
    project = Project(values.get("name") or "scenes")
    start = [int(values["width"]) // 16 * 16, int(values["height"]) // 16 * 16, float(values["fps"]), ""]
    if values.get("picture"):                                        # the page doesn't know which one it was
        start[3] = next((t["start"][3] for t in reversed(project.takes) if t["scene"] == 1 and t["start"][:3] == start[:3]), "")
    scenes = parse(values["scenes"], float(values["seconds"]), values.get("every_scene") or "", float(values.get("together") or 0), project.takes, start)
    quiet = lambda text: None
    found, now = chosen(scenes, project.takes, start, quiet), running(project.name)
    n, _ = choose(scenes, project.takes, start, values.get("run", NEXT), int(values.get("scene") or 0), quiet)
    late, out = set(outdated(scenes, project.takes, found)), []
    for i, one in enumerate(scenes):
        state = "running" if now and one.first <= now[1] and one.last >= now[0] else "next" if n == i + 1 else "done" if i < len(found) else "outdated" if one.first in late else ""
        out += [dict(state=state, take=found[i]["take"] if i < len(found) else 0)] * (one.last - one.first + 1)
    return out


def routes(server):
    from aiohttp import web

    @server.routes.post("/magi2_home/scenes")
    async def look(request):
        try:
            return web.json_response({"scenes": progress(await request.json())})
        except SetupError as e:
            return web.json_response({"wrong": str(e)})
        except (KeyError, TypeError, ValueError, OSError) as e:
            return web.json_response({"wrong": repr(e)}, status=400)


# ---- the nodes

class MAGI2HomeScenes:
    CATEGORY = "MAGI-2 Home"
    RETURN_TYPES = ("STRING", "LATENT", "INT", "MAGI2_SCENE")
    RETURN_NAMES = ("prompt", "latent", "seed", "scene")
    OUTPUT_TOOLTIPS = ("For 'prompt' of Text Encode.", "For 'latent_image' of the sampler.", "For 'seed' of the sampler. Every take has its own.", "For 'Save Scene'.")
    FUNCTION = "make"
    DESCRIPTION = "Several scenes, one after the other. Each goes on where the last one ends. Every Run makes the next scene."

    @classmethod
    def INPUT_TYPES(cls):
        from .official import MAGI2HomeEmptyLatent
        from .continued import MAGI2HomeContinue
        sizes, more = (c.INPUT_TYPES()["required"] for c in (MAGI2HomeEmptyLatent, MAGI2HomeContinue))
        return {"required": {
            "scenes": ("STRING", {"multiline": True, "default": "", "tooltip": "A line --- begins the next scene. Say who does what, and name people as they look. A scene can begin with lines such as seconds: 8, seed: 7, take: 1 or cut: yes."}),
            "name": ("STRING", {"default": "scenes", "tooltip": "The folder in output/magi2_scenes. Another name begins a new clip."}),
            "run": (list(RUNS), {"tooltip": "What the next Run makes. next scene: the first scene that isn't made yet, or whose text, length or seed changed. scene again: one scene once more with another seed; the scenes after it then have to be made again too, and the next Run goes on with them. all scenes: all that 'next scene' would make, one after the other."}),
            "scene": ("INT", {"default": 0, "min": 0, "max": 10000, "tooltip": "For 'scene again': which one. 0: the last one made."}),
            "width": sizes["width"], "height": sizes["height"],
            "seconds": ("FLOAT", {"default": 5.0, "min": 0.1, "max": 3600.0, "step": 0.1, "tooltip": "Length of a scene that has no 'seconds:' of its own."}),
            "vae": ("VAE", {"tooltip": "The Wan 2.2 VAE: wan2.2_vae.safetensors."}),
            "every_scene": ("STRING", {"multiline": True, "default": "", "advanced": True, "tooltip": "Stands before the text of every scene, for example how the people look."}),
            "first_seed": ("INT", {"default": 42, "min": 0, "max": 0xffffffffffffffff, "advanced": True, "tooltip": "Seed of the first scene. The second one gets the next, and so on. Takes made again get others."}),
            "fps": (sizes["fps"][0], {**sizes["fps"][1], "advanced": True}),
            "memory_seconds": more["memory_seconds"], "memory_scale": more["memory_scale"], "seen_seconds": more["seen_seconds"],
        }, "optional": {
            "first_frame": INPUTS["first_frame"],
            **{k: MAGI2HomeContinue.INPUT_TYPES()["optional"][k] for k in ("memory_noise", "memory_until")},
            "together": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 3600.0, "step": 1.0, "round": 0.1, "tooltip": "0: one scene after the other, to look at each first. 10: neighbouring scenes of up to 10 s in all are made in one Run, without a join, as far as it fits your PC. Another number is used as you type it. 'scene again' makes all scenes of a Run again."}),
            "match_detail": MAGI2HomeContinue.INPUT_TYPES()["optional"]["match_detail"],
        }, "hidden": {"node_id": "UNIQUE_ID", "graph": "PROMPT", "extra": "EXTRA_PNGINFO"}}

    @classmethod
    def IS_CHANGED(cls, name=None, **others):
        return Project(name).state() if name is not None else float("nan")

    def make(self, scenes, name, run, scene, width, height, seconds, vae, every_scene="", first_seed=42, fps=12.5, memory_seconds=5., memory_scale=.5, seen_seconds=0., first_frame=None, memory_noise=.08, memory_until=1., together=0., match_detail=0., node_id=None, graph=None, extra=None):    # without the last three: a workflow from before 2.8.3
        from .continued import MAGI2HomeContinue
        from .official import MAGI2HomeEmptyLatent
        say, project, fps = _say(node_id), Project(name), float(fps)
        start = [width // 16 * 16, height // 16 * 16, fps, picture(first_frame)]
        notes = []                                                   # for the sampler's report
        remark = lambda line: (say(line), notes.append(line))
        room = room_for(graph, node_id, *start[:3], memory_seconds * memory_scale ** 2, remark) if together == TOGETHER and graph else None     # another number is the user's own: it is used as typed
        scenes = parse(scenes, seconds, every_scene, together, project.takes, start, room)
        n, before = choose(scenes, project.takes, start, run, scene)
        if n is None:
            from comfy_execution.graph import ExecutionBlocker
            film = project.movie(before, _metadata(graph, extra))
            say(f"All {scenes[-1].last} scenes are there: {project.sub}/{film}. For another take of one, set 'run' to '{AGAIN}'.")
            return {"ui": shown(project, film), "result": tuple(ExecutionBlocker(None) for _ in self.RETURN_TYPES)}
        _making[project.name] = scenes[n - 1].first, scenes[n - 1].last
        one, last = scenes[n - 1], before[-1] if before and not scenes[n - 1].cut else None
        seed = seed_of(one, project.takes, first_seed, last["id"] if last else "")
        W, H, rate = before[0]["made"] if before else start[:3]                      # all scenes of a clip have one size
        memory, overlap = memory_seconds if one.memory is None else one.memory, seen_seconds if one.overlap is None else one.overlap
        if one.last > one.first and together != TOGETHER and graph:
            room_for(graph, node_id, W, H, rate, memory * memory_scale ** 2, remark, "Trying anyway.")(one.seconds, bool(last))
        late = [i for i in outdated(scenes, project.takes, before) if i > one.last]
        if one.last > one.first and any((t["scene"], t.get("last")) == (one.first, one.last) for t in project.takes):
            notes.append(f"{one.name} are one pass, so all of them are made again.")
        made = f"{one.name} of {scenes[-1].last}, {one.seconds:g} s, seed {seed}" + (f", goes on after take {last['take']} of scene {scenes[n - 2].last}" if last else "") + (f". Outdated: {', '.join(map(str, late))}" if late else "")
        say(made + "".join(f". {x.rstrip('.')}" for x in notes))
        notes.insert(0, f"{made}. together {together:g}")
        if last:
            latent, = MAGI2HomeContinue().make(read_end(project.path(last, ".end.mkv"), last["fps"]), vae, one.seconds + TAIL, seen_seconds=overlap, width=W, height=H, model_fps=rate, memory_seconds=memory, memory_scale=memory_scale, memory_noise=memory_noise, memory_until=memory_until, match_detail=match_detail, node_id=None)
        else:
            latent, = MAGI2HomeEmptyLatent().make(W, H, one.seconds + TAIL, rate, node_id=None, **({"first_frame": first_frame, "vae": vae} if first_frame is not None and n == 1 else {}))
        latent = {**latent, NOTES: [*notes, *latent.get(NOTES, ())]}
        job = dict(project=project.name, scenes=scenes, start=start, number=n, seed=seed, after=last["id"] if last else "", before=[t["id"] for t in before], old=last["end"] if last else 0,
                   made=[W, H, rate], fps=last["fps"] if last else rate, film=before[0]["fps"] if before else None, keep=max([memory_seconds + seen_seconds, *((s.memory if s.memory is not None else memory_seconds) + (s.overlap if s.overlap is not None else seen_seconds) for s in scenes)]) + SPARE, all=run == ALL, again=scene if run == AGAIN else None)
        return one.text, latent, seed, job


def rate_in(count, seconds, expected):
    """Frames per second of pictures that last as long as their sound"""
    times = count / expected / max(seconds, 1e-6)
    return expected if abs(times - 1) < .03 else expected * round(times) if times > 1 and abs(times - round(times)) < .03 * times else round(count / max(seconds, 1e-6), 3)


def picture(frame):
    """What tells one first picture from another"""
    if frame is None:
        return ""
    if not isinstance(frame, torch.Tensor):
        frame = next((v for v in (frame.values() if isinstance(frame, dict) else frame if isinstance(frame, (list, tuple)) else ()) if isinstance(v, torch.Tensor)), torch.zeros(1))
    return hashlib.sha256(frame.detach().float().cpu().contiguous().numpy().tobytes()).hexdigest()[:16]


def _metadata(graph, extra):
    from comfy.cli_args import args
    return {} if args.disable_metadata else {**({"prompt": graph} if graph else {}), **(extra or {})}


class MAGI2HomeSaveScene:
    CATEGORY = "MAGI-2 Home"
    RETURN_TYPES = ("VIDEO",)
    RETURN_NAMES = ("video",)
    OUTPUT_TOOLTIPS = ("All scenes so far as one clip.",)
    FUNCTION, OUTPUT_NODE = "save", True
    DESCRIPTION = "Keeps the scene and shows the clip with all scenes so far. It lies in output/magi2_scenes."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "scene": ("MAGI2_SCENE", {"tooltip": "From 'MAGI-2 Home Scenes'."}),
            "images": ("IMAGE", {"tooltip": "From 'MAGI-2 Home Decode'."}), "audio": ("AUDIO", {"tooltip": "From 'MAGI-2 Home Decode'."}),
        }, "optional": {
            "samples": ("MAGI2_SAMPLES,LATENT", {"tooltip": "From the sampler: keeps the latents of every take too."}),
        }, "hidden": {"node_id": "UNIQUE_ID", "graph": "PROMPT", "extra": "EXTRA_PNGINFO"}}

    def save(self, scene, images, audio, samples=None, node_id=None, graph=None, extra=None):
        from comfy_api.latest import InputImpl
        from .continued import at_rate
        say, job, project = _say(node_id), scene, Project(scene["project"])
        n, one = job["number"], job["scenes"][job["number"] - 1]
        rate, heard = int(audio["sample_rate"]), audio["waveform"][0].float().cpu()
        real = rate_in(len(images), heard.shape[-1] / rate, job["fps"])                              # the Refiner doubles it
        fps = job["film"] or real
        if abs(real - fps) > 1e-3:
            images = images[at_rate(len(images), real, fps)]
        if len(images) <= job["old"]:
            raise SetupError("The new scene is missing in these pictures. Use 'MAGI-2 Home Decode' with drop_last_frames on.")
        images = images[:job["old"] + max(1, math.ceil(one.seconds * fps - 1e-6))]                   # without the TAIL
        new = images[job["old"]:]
        heard = torch.nn.functional.pad(heard, (0, max(0, round(len(images) / fps * rate) - heard.shape[-1])))
        number = 1 + max((t["take"] for t in project.takes if t["scene"] == one.first), default=0)
        os.makedirs(os.path.join(project.folder, "scenes"), exist_ok=True)
        file = lambda: f"scene_{one.first:02}{f'_to_{one.last:02}' if one.last > one.first else ''}_take_{number}"
        while os.path.exists(os.path.join(project.folder, "scenes", file() + ".wav")):                                 # of a take whose clip was deleted
            number += 1
        end = min(len(images), round(job["keep"] * fps) + 1)
        take = dict(id=uuid.uuid4().hex[:12], scene=one.first, last=one.last, take=number, file=file(), text=one.text, seconds=one.seconds, seed=job["seed"], asked=one.seed, after=job["after"],
                    start=job["start"] if n == 1 else [*job["start"][:3], ""], frames=len(new), fps=fps, made=job["made"], width=images.shape[2], height=images.shape[1], end=end)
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
        going = left and job["all"] and go_on()
        say(f"{one.name}, take {number}: {len(new) / fps:.2f} s, seed {job['seed']}. " + (f"The next one follows, {left} to go." if going else f"{left} to go: press Run, or set 'run' to '{AGAIN}' for another take." if left else "All scenes are there.") + f" {project.sub}/{film}")
        seen = shown(project, film) if job["again"] is None else {**shown(project, film), "scene_again": [job["again"]]}     # the page then goes back to 'next scene'
        return {"ui": seen, "result": (InputImpl.VideoFromFile(os.path.join(project.folder, film)),)}


def keep_latents(samples, path):
    """The new part of a take as a file that 'MAGI-2 Home Load Latent' can read once it lies in output/latents."""
    from .alisson import Samples
    from . import rescue
    try:
        video, sound, fps, stats = one = _samples(samples)[0]
        os.replace(rescue.save(Samples.of(video, sound, fps, stats, still=one.still, lead=one.lead)), path)
    except Exception as e:                                           # the clip itself is there
        log.warning("Scenes: the latents could not be kept: %s", e)


NODE_CLASS_MAPPINGS = {"MAGI2HomeScenes": MAGI2HomeScenes, "MAGI2HomeSaveScene": MAGI2HomeSaveScene}
NODE_DISPLAY_NAME_MAPPINGS = {"MAGI2HomeScenes": "MAGI-2 Home Scenes", "MAGI2HomeSaveScene": "MAGI-2 Home Save Scene"}
