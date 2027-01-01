"""Clips in a row become one film. Pictures and sound go through in small parts, so a long film never lies in the RAM. A picture that nothing changes stays as the file has it, without a way through RGB;
clips coded alike are put behind each other without coding them again."""
import math
import os
import re
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

CUT, DISSOLVE, BLACK = TRANSITIONS = "cut", "dissolve", "through black"
HIGH, LOSSLESS = QUALITIES = "high", "lossless"
FILMS = (".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi", ".gif", ".mpg", ".mpeg", ".ts")
MOST_GAIN = 12.                                                      # dB: a quiet room is not made as loud as a voice
PEAK = 10 ** (-1 / 20)
NO_PICTURES = "One of the clips has no pictures. Choose another file, or check what is connected to 'MAGI-2 Home Join Clips'."
PART = 1024                                                          # samples in an AAC packet


# --- lengths: whole frames, and the samples follow from them, so nothing drifts

def numbers(text, n, name="cut_start"):
    """'0.5, 0, 1' -> one number of seconds per clip. A single one is for all clips, missing ones are 0."""
    try:
        found = [float(x) for x in re.split(r"[\s,;]+", str(text).strip()) if x]
    except ValueError:
        found = [-1.]
    if any(not 0 <= x < math.inf for x in found):
        raise ValueError(f"{name}: write seconds, one number per clip, for example 0.5, 0, 1. Now it says: {text}")
    return found * n if len(found) == 1 else (found + [0.] * n)[:n]


@dataclass
class Place:
    """Where a clip lies in the film, in frames of the film."""
    start: int                                                       # of the film
    frames: int
    first: int                                                       # frame of the clip that is shown first
    fps: Fraction                                                    # of the clip
    left: int                                                        # frames of the clip that are shown
    fade_in: int = 0
    fade_out: int = 0

    @property
    def end(self):
        return self.start + self.frames

    def source(self, i, fps):
        """Which frame of the clip stands at frame i of its part"""
        return self.first + min(self.left - 1, i if self.fps == fps else math.floor((i + Fraction(1, 2)) * self.fps / fps))          # rounding never shows a frame that was cut off


def plan(clips, fps, transition, seconds, starts, ends):
    """clips: (frames, frames per second) of each. -> a Place for each. dissolve: neighbours overlap by the transition. through black: half of it at the end of one, half at the start of the next."""
    places = []
    for i, (count, rate) in enumerate(clips):
        a, b = round(Fraction(starts[i]) * rate), round(Fraction(ends[i]) * rate)
        left = count - a - b
        if left < 1:
            raise ValueError(f"Clip {i + 1} has {float(count / rate):.2f} s. cut_start and cut_end leave nothing of it.")
        places.append(Place(0, left if rate == fps else max(1, round(left * fps / rate)), a, rate, left))
    whole = 0 if transition == CUT else round(Fraction(seconds) * fps)
    for a, b in zip(places, places[1:]):
        room = min(a.frames, b.frames) // 2                           # two transitions of one clip never meet
        if transition == DISSOLVE:
            a.fade_out = b.fade_in = min(whole, room)
        elif transition == BLACK:
            a.fade_out, b.fade_in = min(whole // 2, room), min(whole - whole // 2, room)
        b.start = a.end - (a.fade_out if transition == DISSOLVE else 0)
    return places


def rate_near(fps, first):
    """A typed 23.976 is the first clip's 24000/1001, or that rate itself"""
    for x in (first, Fraction(round(fps * 1.001) * 1000, 1001)):
        if x and abs(float(x) / fps - 1) < 1e-5:
            return x
    return Fraction(fps).limit_denominator(1001)


def sample(frame, fps, rate):
    return round(Fraction(frame) * rate / fps)


def in_order(names):
    """clip2 before clip10"""
    return sorted(names, key=lambda n: [(0, int(x), "") if x.isdecimal() else (1, 0, x) for x in re.split(r"(\d+)", n.lower()) if x])


def in_folder(folder):
    return [os.path.join(folder, n) for n in in_order(os.listdir(folder)) if n.lower().endswith(FILMS) and not n.startswith(".") and os.path.isfile(os.path.join(folder, n))]


# --- sound: numpy [channels, samples]

def loudness(wave, rate):
    """LUFS as in ITU-R BS.1770-4, or None for silence and clips under 0.4 s with nothing in them."""
    from scipy.signal import lfilter
    power = []
    for f0, gain, q in ((1681.974450955533, 3.999843853973347, .7071752369554196), (38.13547087602444, None, .5003270373238773)):
        k = math.tan(math.pi * f0 / rate)
        if gain is not None:
            vh = 10 ** (gain / 20)
            vb, a0 = vh ** .4996667741545416, 1 + k / q + k * k
            b = [(vh + vb * k / q + k * k) / a0, 2 * (k * k - vh) / a0, (vh - vb * k / q + k * k) / a0]
        else:
            b, a0 = [1., -2., 1.], 1 + k / q + k * k
        power.append((b, [1., 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0]))
    size, hop = round(.4 * rate), round(.1 * rate)
    if wave.shape[-1] < size:
        wave = np.pad(wave, ((0, 0), (0, size - wave.shape[-1])))
    total = np.zeros((wave.shape[-1] - size) // hop + 1)
    for channel in wave:
        x = channel.astype(np.float64)
        for b, a in power:
            x = lfilter(b, a, x)
        add = np.concatenate([[0.], np.cumsum(x * x)])
        at = np.arange(len(total)) * hop
        total += (add[at + size] - add[at]) / size
    level = lambda p: -.691 + 10 * math.log10(p)
    loud = total[total > 10 ** ((-70 + .691) / 10)]
    if not len(loud):
        return None
    loud = loud[loud > loud.mean() / 10]
    return level(loud.mean())


def gain(level, wanted, wave):
    """How much louder this clip gets. Nothing gets louder than full scale."""
    if level is None or wanted is None:
        return 1.
    g = 10 ** (min(max(wanted - level, -MOST_GAIN), MOST_GAIN) / 20)
    peak = float(np.abs(wave).max()) if wave.size else 0.
    return g if g <= 1 or not peak else max(1., min(g, PEAK / peak))


def resampled(wave, old, new):
    from scipy.signal import resample_poly
    same = math.gcd(old, new)
    return wave if old == new else resample_poly(wave, new // same, old // same, axis=-1).astype(np.float32)


def exactly(wave, first, n, rate):
    """n samples from `first` on. Files often end a few hundredths too early: the last moment, mirrored, fills them. More than that is silence."""
    wave = wave[:, first:first + n]
    gap = n - wave.shape[-1]
    if not gap:
        return wave
    more = wave[:, ::-1][:, :gap] if gap <= min(.1 * rate, wave.shape[-1]) else np.zeros((len(wave), gap), np.float32)
    return np.concatenate([wave, more], 1)


def smooth(before, wave, n):
    """At a cut: the last moment before it, mirrored, fades out over the first n samples after it. So the sound never jumps, and its loudness has no hole. Changes `wave`."""
    n = min(n, before.shape[-1], wave.shape[-1])
    if n > 0:
        w = (np.arange(n, dtype=np.float32) + 1) / (n + 1)
        wave[:, :n] = wave[:, :n] * w + before[:, ::-1][:, :n] * (1 - w)


def ramp(n):
    return np.sin((np.arange(n, dtype=np.float32) + .5) / max(1, n) * np.pi / 2)


class Track:
    """The film's sound, clip after clip. add() gives what is finished."""
    def __init__(self, transition, fade):
        self.transition, self.fade, self.tail, self.before = transition, fade, None, None

    def add(self, wave, start, end):
        """wave: of one clip, [2, samples]. start, end: samples of its transitions."""
        wave = np.array(wave, dtype=np.float32)
        if self.transition == CUT:
            if self.before is not None:
                smooth(self.before, wave, self.fade)
            self.before = wave[:, wave.shape[-1] - min(self.fade, wave.shape[-1]):].copy()
            return wave
        if start:
            wave[:, :start] *= ramp(start)
        if end:
            wave[:, -end:] *= ramp(end)[::-1]
        if self.transition == BLACK:
            return wave
        if self.tail is not None and start:
            wave[:, :start] += self.tail
        self.tail = wave[:, wave.shape[-1] - end:].copy()
        return wave[:, :wave.shape[-1] - end]


# --- reading

@dataclass(frozen=True)
class Look:
    """How the pictures of a file are stored"""
    width: int
    height: int
    format: str
    space: int
    range: int
    primaries: int
    curve: int


def starts_anew(packet, extra):
    """Whether an H.264 packet as in an MP4 holds an IDR picture: nothing after it refers to anything before it. Other key pictures don't promise that."""
    if extra[:1] != b"\x01" or len(extra) < 5:
        return False
    size, at = (extra[4] & 3) + 1, 0
    while at + size < len(packet):
        if packet[at + size] & 31 == 5:
            return True
        at += size + int.from_bytes(packet[at:at + size], "big")
    return False


class Film:
    """A clip from a file. source: a path or a file in the RAM. window: (from second, seconds or 0), if ComfyUI cut it. straight: its pictures can be taken as they are, neither turned nor cropped."""
    def __init__(self, source, window=(0., 0.), straight=True):
        import av
        self.source, self.window, self.straight = source, window, straight
        with self.open() as box:
            if not box.streams.video:
                raise ValueError(NO_PICTURES)
            v = box.streams.video[0]
            self.codec, self.extra, self.base = v.codec.canonical_name, bytes(v.codec_context.extradata or b""), v.time_base
            exact = Fraction(v.average_rate or v.guessed_rate or 25)
            near = exact.limit_denominator(1001)                     # 23.976 as 24000/1001, however the file rounds it
            self.fps = near if abs(near / exact - 1) < 1e-6 else exact.limit_denominator(100000)
            zero = math.floor(window[0] / v.time_base) if window[0] else 0
            stop = math.floor((window[0] + window[1]) / v.time_base) if window[1] else math.inf
            self.zero, self.stop = zero, stop
            self.packets, self.fresh = [], False
            for p in box.demux(v):
                if p.size and not getattr(p, "is_discard", False):
                    if not self.packets:
                        self.fresh = self.codec == "h264" and starts_anew(bytes(p), self.extra)
                    self.packets.append((p.pts, p.dts))
            self.count = sum(p is None or zero <= p < stop for p, _ in self.packets)
        times = sorted(p for p, _ in self.packets if p is not None and zero <= p < stop)
        self.times = [float((t - times[0]) * self.base) for t in times]
        if any(abs(t * self.fps - i) >= .5 for i, t in enumerate(self.times)):      # a phone's uneven times: its frames are taken by the clock, so the sound stays with them
            self.count = round(self.times[-1] * self.fps) + 1
        else:
            self.times = None
        self.look, self.begin = None, window[0]                      # second of the first picture: some files don't begin at 0
        with self.open() as box:                                     # the first picture says what the file doesn't
            for f in self._decoded(box):
                c = f.format.name
                self.look = Look(f.width, f.height, c, *(int(x or 0) for x in (f.colorspace, f.color_range, getattr(f, "color_primaries", 2), getattr(f, "color_trc", 2))))
                self.begin = window[0] if f.time is None else float(f.time)
                self.turn = round((getattr(f, "rotation", 0) or 0) / 90) % 4
                self.straight = straight and not self.turn
                break
        if self.look is None or not self.count:
            raise ValueError(NO_PICTURES)
        with self.open() as box:
            s = self._voice(box)
            self.rate = int(s.sample_rate) if s is not None else 0

    def open(self):
        import av
        if hasattr(self.source, "seek"):
            self.source.seek(0)
        return av.open(self.source, mode="r")

    @staticmethod
    def _voice(box):
        return next((s for s in reversed(box.streams.audio) if s.codec_context is not None and s.sample_rate), None)

    def _decoded(self, box):
        import av
        v = box.streams.video[0]
        v.thread_type = "AUTO"
        if self.zero > 0:
            box.seek(self.zero, stream=v)
        for packet in box.demux(v):
            try:
                some = packet.decode()
            except av.error.InvalidDataError:
                continue
            for f in some:
                if f.pts is not None and f.pts >= self.stop:
                    return
                if f.pts is None or f.pts >= self.zero:
                    yield f

    def frames(self):
        with self.open() as box:
            some = self._decoded(box)
            if self.times is None:
                yield from some
                return
            last, i = None, 0
            for f in some:
                while last is not None and i < self.count and (i + .5) / self.fps < float(f.time) - self.begin:
                    yield last
                    i += 1
                last = f
            for _ in range(i, self.count):
                yield last

    def upright(self):
        """The same for a phone held upright: its file says how far to turn the pictures"""
        for f in self.frames():
            yield np.ascontiguousarray(np.rot90(rgb(f), self.turn))

    def sound(self):
        """(wave [1 or 2, samples], rate) or None. It begins with the first picture: a sound that comes later gets silence in front."""
        import av
        with self.open() as box:
            s = self._voice(box)
            if s is None:
                return None
            shape = "mono" if s.codec_context.layout.nb_channels == 1 else "stereo"
            turn, parts, at = av.audio.resampler.AudioResampler(format="fltp", layout=shape, rate=s.sample_rate), [], None
            end = self.window[0] + self.window[1] if self.window[1] else math.inf
            for packet in box.demux(s):
                try:
                    some = packet.decode()
                except av.error.InvalidDataError:
                    continue
                for f in some:
                    if f.time is not None and f.time >= end:
                        break
                    if at is None:
                        at = float(f.time or 0)
                    parts += [x.to_ndarray() for x in turn.resample(f)]
            if not parts:
                return None
            wave, off = np.concatenate(parts, 1).astype(np.float32), round((at - self.begin) * s.sample_rate)
            wave = np.pad(wave, ((0, 0), (off, 0))) if off > 0 else wave[:, -off:] if off else wave
            return (wave, int(s.sample_rate)) if wave.shape[-1] else None

    def steps(self):
        """(which frame is shown, when it is decoded) of each packet, counted in frames, or None if the file's times aren't even."""
        if any(p is None or d is None for p, d in self.packets) or len(self.packets) != self.count or not self.fresh:
            return None
        first = min(p for p, _ in self.packets)
        exact = [[(t - first) * self.base * self.fps for t in x] for x in self.packets]
        whole = [tuple(map(round, x)) for x in exact]
        even = all(abs(a - b) < .1 for x, y in zip(exact, whole) for a, b in zip(x, y))
        return whole if even and sorted(p for p, _ in whole) == list(range(self.count)) and all(a[1] < b[1] for a, b in zip(whole, whole[1:])) else None


def alike(films, fps):
    """[steps] of each clip if they can be put behind each other as they are coded, else None"""
    a = films[0]
    if not all(isinstance(f, Film) and f.straight and f.window == (0., 0.) and f.codec == "h264" and f.extra[:1] == b"\x01" and (f.extra, f.look, f.fps) == (a.extra, a.look, fps) for f in films):
        return None
    steps, last, start = [f.steps() for f in films], -math.inf, 0
    for f, s in zip(films, steps):
        if s is None or s[0][1] + start <= last:
            return None
        last, start = s[-1][1] + start, start + f.count
    return steps


# --- pictures: a frame of a file (av.VideoFrame) or [h, w, 3] in bytes

def rgb(frame):
    return frame if isinstance(frame, np.ndarray) else frame.to_ndarray(format="rgb24")


def mixed(a, b, w):
    """w: how much of b. b None: black"""
    a = rgb(a).astype(np.float32) * (1 - w)
    return np.rint(a if b is None else a + rgb(b).astype(np.float32) * w).astype(np.uint8)


def film(clips, places, fps, transition, fit):
    """The film's frames in order. clips: functions that give a clip's frames one after the other. fit: brings a frame to the film's size."""
    tail = []
    for give, p in zip(clips, places):
        source, at, shown, kept = iter(give()), -1, None, []
        for i in range(p.frames):
            while at < p.source(i, fps):
                new = next(source, None)
                if new is None:                                      # a file with fewer pictures than it says holds its last one
                    break
                at, shown = at + 1, new
            if shown is None:
                raise ValueError(NO_PICTURES)
            frame = fit(shown)
            left = p.frames - i                                      # with this one
            if transition == DISSOLVE and i < p.fade_in:
                frame = mixed(tail[i], frame, (i + 1) / (p.fade_in + 1))
            elif transition == BLACK and i < p.fade_in:
                frame = mixed(frame, None, 1 - (i + 1) / (p.fade_in + 1))
            if transition == BLACK and left <= p.fade_out:
                frame = mixed(frame, None, 1 - left / (p.fade_out + 1))
            if transition == DISSOLVE and left <= p.fade_out:
                kept.append(frame)
            else:
                yield frame
        if hasattr(source, "close"):
            source.close()
        tail = kept


# --- writing

class Writer:
    """An MP4 (or MOV without loss). Sound and pictures lie beside each other in the file."""
    def __init__(self, path, fps, rate, quality, look=None, size=None, template=None):
        import av
        self.fps, self.rate, self.look, self.lossless = fps, rate, look, quality == LOSSLESS
        self.out = av.open(path, "w", format="mov" if self.lossless else "mp4", options={"movflags": "use_metadata_tags+faststart"})
        try:
            if template is not None:
                add = getattr(self.out, "add_stream_from_template", None)
                self.video = add(template) if add else self.out.add_stream(template=template)
                self.video.time_base = 1 / fps
            else:
                v = self.video = self.out.add_stream("libx264", rate=fps)
                v.width, v.height, v.pix_fmt = *size, look.format if look else "yuv420p"
                v.options = {"qp": "0", "preset": "fast"} if self.lossless else {"crf": "14", "preset": "medium"}
                c = v.codec_context
                c.colorspace, c.color_range, c.color_primaries, c.color_trc = (look.space, look.range, look.primaries, look.curve) if look else (1, 1, 1, 1)
            self.audio = self.out.add_stream("pcm_f32le" if self.lossless else "aac", rate=rate, layout="stereo") if rate else None
            if rate and not self.lossless:
                self.audio.bit_rate = 192000
        except BaseException:
            self.out.close()
            raise
        self.waiting, self.heard, self.shown = np.zeros((2, 0), np.float32), 0, 0

    def picture(self, frame):
        import av
        look = self.look
        if isinstance(frame, np.ndarray):
            spaces = {1: "ITU709", 9: "BT2020"}
            frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(frame), format="rgb24")
            frame = frame.reformat(format=look.format if look else "yuv420p", dst_colorspace=spaces.get(look.space if look else 1, "ITU601"), dst_color_range="JPEG" if look and look.range == 2 else "MPEG")
        else:
            frame.pict_type = 0                                      # the encoder decides, not the old file
        frame.pts, frame.time_base = self.shown, 1 / self.fps
        for p in self.video.encode(frame):
            self.out.mux(p)
        self.shown += 1
        self._listen()

    def packet(self, packet, pts, dts):
        packet.stream, packet.time_base = self.video, 1 / self.fps
        packet.pts, packet.dts, packet.duration = pts, dts, 1
        self.out.mux(packet)
        self.shown += 1
        self._listen()

    def sound(self, wave):
        if self.audio is not None:
            self.waiting = np.concatenate([self.waiting, wave], 1)

    def _listen(self, all=False):
        """Writes the sound up to the last picture"""
        import av
        if self.audio is None:
            return
        n = self.waiting.shape[-1]
        n = n if all else max(0, min(n, sample(self.shown, self.fps, self.rate) - self.heard) // PART * PART)
        for i in range(0, n, PART):
            f = av.AudioFrame.from_ndarray(np.ascontiguousarray(self.waiting[:, i:min(n, i + PART)]), format="fltp", layout="stereo")
            f.sample_rate, f.pts, f.time_base = self.rate, self.heard, Fraction(1, self.rate)
            self.heard += f.samples
            for p in self.audio.encode(f):
                self.out.mux(p)
        self.waiting = self.waiting[:, n:]

    def close(self, coded=True):
        self._listen(all=True)
        for s in ([self.video] if coded else []) + ([self.audio] if self.audio is not None else []):
            for p in s.encode():
                self.out.mux(p)
        self.out.close()
