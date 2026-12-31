"""'MAGI-2 Home Compare Clips': several clips in one video, with their names. It reads and writes a few frames at a time, so long clips don't fill the RAM."""
import math
import os
import uuid

import numpy as np
import torch
from comfy_api.latest import InputImpl, io

from .engine import references as R, system
from .engine.continued import pieces, steady, whole
from .engine.inputs import _resample, scaled
from .engine.scenes import _open, _sound_packets, rate_of
from .engine.settings import SetupError
from .nodes import _say

MOST, AT_ONCE = 32, 4                                                # clips; frames of each that are in the RAM
AUTO, SIDE, ABOVE, GRID, LINE, DIFFERENCE, TURNS = LAYOUTS = "auto", "side by side", "one above the other", "grid", "moving line", "difference", "one after the other"
PART, BOTH = ZOOMS = "only the part", "whole picture and part"
LONGEST = 3840                                                       # phones and browsers play no wider or higher H.264
TEXT, BAR = .036, (18, 18, 18)                                       # height of the names beside the width of the video: readable on a phone
FONTS = ("C:/Windows/Fonts/arial.ttf", "/System/Library/Fonts/Helvetica.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/TTF/DejaVuSans.ttf", "C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/YuGothM.ttc", "C:/Windows/Fonts/malgun.ttf", "/System/Library/Fonts/Supplemental/Arial Unicode.ttf", "/System/Library/Fonts/Hiragino Sans GB.ttc",
         "/System/Library/Fonts/AppleSDGothicNeo.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc", "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc")


class Clip:
    """Gives the frames of a clip one after the other, at another frame rate if need be. After the last one it keeps giving the last one."""
    def __init__(self, video, fps, audio=None):
        video = steady(video)
        self.fps = float(fps if isinstance(video, torch.Tensor) else video.get_frame_rate() if hasattr(video, "get_frame_rate") else video.get_components().frame_rate)
        self.heard, self.audio, self.count, self.over = [], audio, 0, False
        self.source, self.part, self.at = pieces(video, self.heard if audio is None else None, AT_ONCE), None, 0
        self._more()
        if self.part is None:
            raise SetupError("One of the clips has no pictures. Check what is connected to 'MAGI-2 Home Compare Clips'.")
        self.size = self.part.shape[2], self.part.shape[1]
        self.shape = lambda x: x

    def _more(self):
        part = next(self.source, None)
        if part is None:
            self.over = True
            return
        self.first, self.part, self.shown = self.count, part, None
        self.count += len(part)

    def frame(self, i, fps):
        """Frame i of a video with fps frames per second, [h, w, 3] in bytes, or None after the clip's end."""
        at = math.floor((i + .5) * self.fps / fps + 1e-6)
        while not self.over and at >= self.count:
            self._more()
        self.ended = at >= self.count
        if self.shown is None:
            self.shown = self.shape(self.part).float().clamp(0, 1).mul(255).round().byte().cpu().numpy()
        return self.shown[min(at, self.count - 1) - self.first]

    def sound(self):
        if self.audio is not None:
            return R.sound(self.audio)
        return R.sound({"waveform": self.heard[0], "sample_rate": self.heard[1]}) if self.heard and self.heard[0].numel() else None


def columns(n, w, h):
    """How many beside each other: as large as possible on a wide screen and on a square one, as in a chat or on a phone."""
    def seen(c):
        W, H = c * w, math.ceil(n / c) * h
        return sum(min(a / W, 1 / H) for a in (16 / 9, 1))
    return max(range(1, n + 1), key=lambda c: (round(seen(c), 6), c))


def even(x):
    return max(2, round(x / 2) * 2)


def lacks(font, text):
    """The letters that the font has no picture for"""
    empty = lambda c: (lambda m: (m.size, bytes(m)))(font.getmask(c))
    box = empty("\uffff")
    return [c for c in set(text) if not c.isspace() and empty(c) == box]


def letters(text):
    """(what is written, size -> font). Pillow's own font knows few letters, not even ×: then the one of the PC's fonts that has most of them, and similar letters for some that are still missing."""
    from PIL import ImageFont
    fonts = [ImageFont.load_default, *((lambda size, file=file: ImageFont.truetype(file, size)) for file in FONTS if os.path.exists(file))]
    best, least = fonts[0], len(text) + 1
    for font in fonts:
        missing = len(lacks(font(40), text))
        if missing < least:
            best, least = font, missing
        if not missing:
            return text, font
    return text.translate({ord(a): b for a, b in zip("×−–—’‘“”…·→", ("x", "-", "-", "-", "'", "'", '"', '"', "...", "-", "->"))}), best


def lines_of(text, width, size):
    """(the font, up to two lines) in which a name fits into this width. Long names get smaller letters."""
    text, font = letters(text)
    while True:
        f, words = font(size), text.split()
        if f.getlength(text) <= width:
            return f, [text]
        cut = [(max(f.getlength(" ".join(words[:i])), f.getlength(" ".join(words[i:]))), i) for i in range(1, len(words))]
        if cut and min(cut)[0] <= width:
            return f, [" ".join(words[:min(cut)[1]]), " ".join(words[min(cut)[1]:])]
        if size <= 8:
            return f, [text]
        size = max(8, int(size * .92))


def bar(names, widths, size):
    """The names beside each other, each in the middle of its width, [h, sum of widths, 3]."""
    from PIL import Image, ImageDraw
    fitting = [lines_of(name, w * .94, size) for name, w in zip(names, widths)]
    high = even(size * (1.7 + 1.15 * (max(len(some) for _, some in fitting) - 1)))
    picture = Image.new("RGB", (sum(widths), high), BAR)
    draw, x = ImageDraw.Draw(picture), 0
    for (f, some), w in zip(fitting, widths):
        for i, line in enumerate(some):
            draw.text((x + w / 2, high / 2 + (i - (len(some) - 1) / 2) * f.size * 1.15), line, font=f, fill="white", anchor="mm")
        x += w
    return np.asarray(picture)


def part_of(size, zoom, x, y):
    """(left, top, width, height) of the enlarged part. x, y: its middle, from 0 to 1."""
    w, h = (max(1, round(s / zoom)) for s in size)
    return round(min(max(x * size[0] - w / 2, 0), size[0] - w)), round(min(max(y * size[1] - h / 2, 0), size[1] - h)), w, h


def look(cell, zoom, x, y, both):
    """What is done with the frames [n, h, w, 3] of a clip so that they fill its cell. (function, the cell with the enlarged part)"""
    w, h = cell
    tall = h > w                                                     # the part stands beside a tall picture and below a wide one

    def shape(frames):
        size = frames.shape[2], frames.shape[1]
        fill = lambda some: some if (some.shape[2], some.shape[1]) == cell else scaled(some.movedim(-1, 1), w, h, "pad").movedim(1, -1)
        if zoom <= 1:
            return fill(frames)
        a, b, c, d = part_of(size, zoom, x, y)
        near = fill(frames[:, b:b + d, a:a + c])
        if not both:
            return near
        full, scale = fill(frames).clone(), min(w / size[0], h / size[1])
        left, top = (w - size[0] * scale) / 2 + a * scale, (h - size[1] * scale) / 2 + b * scale
        l, t, r, u, thick = round(left), round(top), round(left + c * scale), round(top + d * scale), max(2, w // 320)
        yellow = torch.tensor([1., .8, 0.], dtype=full.dtype, device=full.device)
        for box in ((slice(t, t + thick), slice(l, r)), (slice(max(0, u - thick), u), slice(l, r)), (slice(t, u), slice(l, l + thick)), (slice(t, u), slice(max(0, r - thick), r))):
            full[:, box[0], box[1]] = yellow
        return torch.cat([full, near], 2 if tall else 1)

    return shape, ((w * 2, h) if tall else (w, h * 2)) if both and zoom > 1 else cell


class Board:
    """Where everything stands in the video."""
    def __init__(self, layout, names, cell, extra, name_size, width, across=0):
        self.layout, n = layout, len(names)
        self.names = [f"{x} minus {names[0]}" if x and names[0] else x for x in names[1:]] if layout == DIFFERENCE and n > 1 else names
        n = len(self.names)
        self.across = 1 if layout in (LINE, TURNS, ABOVE) else n if layout == SIDE else math.ceil(math.sqrt(n)) if layout == GRID else columns(n, *extra)
        if across and layout in (AUTO, GRID):
            self.across = min(across, n)
        self.down = 1 if layout in (LINE, TURNS) else math.ceil(n / self.across)
        scale = width / (self.across * extra[0]) if width else min(1, LONGEST / (self.across * extra[0]), LONGEST / (self.down * extra[1] * 1.1))
        self.cell = tuple(max(2, int(x * scale / 2 + 1e-6) * 2) for x in cell)
        self.w, self.h = self.cell[0] * round(extra[0] / cell[0]), self.cell[1] * round(extra[1] / cell[1])
        self.width = max(self.across * self.w, even(width))
        size = round(self.width * TEXT * name_size)
        self.bars, blank = [], any(self.names) and size > 0
        if blank and layout == TURNS:
            some = [bar([x], [self.w], size) for x in self.names]
            high = max(len(b) for b in some)
            self.bars = [np.concatenate([b, np.full((high - len(b), self.w, 3), BAR, np.uint8)]) for b in some]
        elif blank and layout == LINE:
            edges = [round(self.w * i / n) for i in range(n + 1)]
            self.bars = [bar(self.names, [b - a for a, b in zip(edges, edges[1:])], size)]
        elif blank:
            rows = [self.names[i:i + self.across] for i in range(0, n, self.across)]
            self.bars = [bar(row, [self.w] * len(row), size) for row in rows]
        self.height = self.down * self.h + (len(self.bars[0]) if self.bars and layout in (LINE, TURNS) else sum(map(len, self.bars)))
        self.black = np.zeros((self.height, self.width, 3), np.uint8)

    def draw(self, frames, seconds, line_seconds, strength):
        """frames: one of each clip, for 'one after the other' [(which, frame)]."""
        out = self.black.copy()
        if self.layout == TURNS:
            which, out[:self.h] = frames[0][0], frames[0][1]
            if self.bars:
                out[self.h:] = self.bars[which]
        elif self.layout == LINE:
            n, thick = len(frames), max(2, self.w // 400)
            move = .8 * math.sin(2 * math.pi * seconds / line_seconds) if line_seconds > 0 else 0
            edges = [0, *(round(self.w * (i + move) / n) for i in range(1, n)), self.w]
            for frame, a, b in zip(frames, edges, edges[1:]):
                out[:self.h, a:b] = frame[:, a:b]
            for x in edges[1:-1]:
                out[:self.h, max(0, x - thick // 2):x - thick // 2 + thick] = 255
            if self.bars:
                out[self.h:] = self.bars[0]
        else:
            if self.layout == DIFFERENCE and len(frames) > 1:
                frames = [np.minimum(np.abs(x.astype(np.int16) - frames[0]) * float(strength), 255).astype(np.uint8) for x in frames[1:]]
            top = 0
            for row in range(self.down):
                some = frames[row * self.across:(row + 1) * self.across]
                left = (self.width - len(some) * self.w) // 2       # a row that isn't full stands in the middle
                for i, frame in enumerate(some):
                    out[top:top + self.h, left + i * self.w:left + (i + 1) * self.w] = frame
                top += self.h
                if self.bars:
                    out[top:top + len(self.bars[row]), left:left + len(some) * self.w] = self.bars[row]
                    top += len(self.bars[row])
        return out


def sound_of(clips, layout, which, seconds):
    """(wave [2, samples], rate) or None. seconds: how long the video shows each clip."""
    if not which:
        return None
    sounds = [c.sound() for c in clips]
    if not any(sounds):
        return None
    if layout == TURNS:
        rate = max(s.sample_rate for s in sounds if s)
        ends = [round(sum(seconds[:i]) * rate) for i in range(len(clips) + 1)]
        out = torch.zeros(2, ends[-1])
        for s, c, a, b in zip(sounds, clips, ends, ends[1:]):
            if s:
                one = _resample(whole(s, c.count / c.fps), s.sample_rate, rate)[:2, :b - a]
                out[:, a:a + one.shape[-1]] = one.expand(2, -1)
        return out, rate
    chosen = min(which, len(clips)) - 1
    s = next(sounds[i % len(clips)] for i in range(chosen, chosen + len(clips)) if sounds[i % len(clips)])
    return whole(s, seconds[0])[:2].expand(2, -1).clone(), s.sample_rate


def write(path, frames, size, fps, sound):
    """frames: an iterator of [h, w, 3] in bytes. sound: called after the last one."""
    import av
    with _open(path) as out:
        video, heard = out.add_stream("libx264", rate=rate_of(fps)), out.add_stream("aac", rate=48000)
        video.width, video.height, video.pix_fmt = *size, "yuv420p"
        video.options = {"crf": "14", "preset": "fast", "x264-params": "colorprim=bt709:transfer=bt709:colormatrix=bt709"}
        heard.bit_rate = 192000
        for frame in frames:
            for packet in video.encode(av.VideoFrame.from_ndarray(frame, format="rgb24").reformat(format="yuv420p", dst_colorspace="ITU709", dst_color_range="MPEG")):
                out.mux(packet)
        for packet in video.encode():
            out.mux(packet)
        wave, rate = sound()
        for packet in _sound_packets(heard, _resample(wave, rate, 48000).contiguous(), 48000):
            out.mux(packet)


class MAGI2HomeCompareClips(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        wire = io.MultiType.Input("clip", types=[io.Video, io.Image])
        return io.Schema(
            node_id="MAGI2HomeCompareClips", display_name="MAGI-2 Home Compare Clips", category="MAGI-2 Home/Tools", is_input_list=True,
            description="Several clips in one video, each with its name. Connect 'Save Video'.",
            inputs=[io.Autogrow.Input("clips", template=io.Autogrow.TemplateNames(wire, names=[f"clip_{i}" for i in range(1, MOST + 1)], min=1), tooltip="Videos or pictures. A new slot appears when the last one is connected. Several clips from one 'MAGI-2 Home Decode' need only one slot. Sizes, lengths and frame rates may differ."),
                    io.String.Input("names", multiline=True, default="", placeholder="One name per line", tooltip="One line per clip, for example its settings. A line with only a space: no name."),
                    io.Combo.Input("layout", options=list(LAYOUTS), default=AUTO, tooltip="auto: as large as possible on a PC and on a phone. moving line: the clips lie on each other, a line moves between them. difference: what each clip has other than the first."),
                    io.Int.Input("sound_from", default=1, min=0, max=MOST * 100, tooltip="Whose sound you hear. 0: silent. 'one after the other' plays every clip with its own."),
                    io.Float.Input("zoom", default=1.0, min=1.0, max=64.0, step=0.1, tooltip="Enlarges the same part of all clips. 1: off."),
                    io.Float.Input("zoom_x", default=0.5, min=0.0, max=1.0, step=0.01, advanced=True, tooltip="The middle of the part. 0: left edge, 1: right edge."),
                    io.Float.Input("zoom_y", default=0.5, min=0.0, max=1.0, step=0.01, advanced=True, tooltip="The middle of the part. 0: top, 1: bottom."),
                    io.Combo.Input("zoom_shows", options=list(ZOOMS), default=PART, advanced=True, tooltip="Whether the whole picture stays beside the enlarged part."),
                    io.Float.Input("line_seconds", default=4.0, min=0.0, max=3600.0, step=0.1, advanced=True, tooltip="For 'moving line': how long it takes to both sides and back. 0: it stays in the middle."),
                    io.Float.Input("difference_strength", default=4.0, min=0.1, max=255.0, step=0.1, advanced=True, tooltip="For 'difference': how much brighter it is shown."),
                    io.Float.Input("name_size", default=1.0, min=0.0, max=10.0, step=0.1, advanced=True, tooltip="Size of the names. 0: none."),
                    io.Int.Input("width", default=0, min=0, max=16384, step=2, advanced=True, tooltip="Of the whole video. 0: the clips keep their size, up to 3840 for all together."),
                    io.Float.Input("fps", default=12.5, min=0.1, max=1000.0, step=0.01, advanced=True, tooltip="Only for clips that come as frames. Connect 'fps' of 'MAGI-2 Home Decode'."),
                    io.Audio.Input("audio", optional=True, tooltip="The sound of clips that come as frames. Beside videos only, it replaces the sound."),
                    io.Int.Input("columns", default=0, min=0, max=MOST * 100, optional=True, advanced=True, tooltip="How many clips beside each other, for the layouts auto and grid. 0: auto.")],
            outputs=[io.Video.Output(display_name="video", tooltip="For 'Save Video'.")],
            hidden=[io.Hidden.unique_id])

    @classmethod
    def execute(cls, clips, names, layout, sound_from, zoom, zoom_x, zoom_y, zoom_shows, line_seconds, difference_strength, name_size, width, fps, audio=None, columns=(0,)):
        import folder_paths
        from comfy import model_management as mm
        from comfy.utils import ProgressBar
        layout, which, zoom = layout[0], sound_from[0], zoom[0]
        found = [x for name in sorted(clips, key=lambda n: int(n.rsplit("_", 1)[1])) for x in (clips[name] if isinstance(clips[name], (list, tuple)) else [clips[name]]) if x is not None]
        if not found:
            raise SetupError("There is nothing to compare. Connect at least one clip to 'MAGI-2 Home Compare Clips'.")
        audio, loose = [x for x in audio or [] if x is not None], [i for i, x in enumerate(found) if isinstance(x, torch.Tensor)]
        turn = {i: k for k, i in enumerate(loose)}
        films = [Clip(x, fps[min(turn.get(i, 0), len(fps) - 1)], audio[turn[i]] if i in turn and turn[i] < len(audio) else audio[0] if audio and not loose else None) for i, x in enumerate(found)]
        written = "\n".join(names).split("\n") if any(names) else []
        titles = [written[i].strip() if i < len(written) and written[i] else f"Clip {i + 1}" for i in range(len(films))]
        rate = max(c.fps for c in films)
        cell = max((c.size for c in films), key=lambda s: s[0] * s[1])
        both = zoom_shows[0] == BOTH
        board = Board(layout, titles, cell, look(cell, zoom, zoom_x[0], zoom_y[0], both)[1], name_size[0], width[0], columns[0])
        for c in films:
            c.shape, _ = look(board.cell, zoom, zoom_x[0], zoom_y[0], both)
        node_id = cls.hidden.unique_id
        say, step, seconds = _say(node_id[0] if isinstance(node_id, list) else node_id), 0, []
        progress = ProgressBar(1)

        def frames():
            nonlocal step
            for which_one, group in enumerate([[c] for c in films] if layout == TURNS else [films]):
                i = 0
                while True:
                    mm.throw_exception_if_processing_interrupted()
                    some = [c.frame(i, rate) for c in group]
                    if i and all(c.ended for c in group):
                        break
                    yield board.draw([(which_one, some[0])] if layout == TURNS else some, i / rate, line_seconds[0], difference_strength[0])
                    i, step = i + 1, step + 1
                    if step % 25 == 0:
                        progress.update_absolute(0, 1)
                        say(f"{step / rate:.0f} s written")
                seconds.append(i / rate)

        def sound():
            return sound_of(films, layout, which, seconds) or (torch.zeros(2, round(sum(seconds) * 48000)), 48000)

        folder = folder_paths.get_temp_directory()
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, f"magi2_compare_{uuid.uuid4().hex[:12]}.mp4")
        try:
            write(path, frames(), (board.width, board.height), rate, sound)
        except BaseException:
            system.remove(path)
            raise
        progress.update_absolute(1, 1)
        say(f"{len(films)} clips, {board.width} x {board.height}, {sum(seconds):.2f} s at {rate:g} frames per second")
        return io.NodeOutput(InputImpl.VideoFromFile(path))


NODE_CLASS_MAPPINGS = {"MAGI2HomeCompareClips": MAGI2HomeCompareClips}
NODE_DISPLAY_NAME_MAPPINGS = {"MAGI2HomeCompareClips": "MAGI-2 Home Compare Clips"}
