"""What 'MAGI-2 Home Save Clip' writes beside the clip: a GIF, a WebP, its single pictures or its sound. And the subtitles it draws into the picture."""
import os
from pathlib import Path
import re
import tempfile
import wave as wav

import numpy as np

NOTHING, GIF, WEBP, PICTURES, SOUND = CHOICES = ["nothing", "GIF", "WebP", "single pictures", "sound alone"]
WIDE = 640                                                           # pixels: a larger GIF has tens of MB
TIME = r"(?:(\d+):)?(\d+):(\d+)[.,](\d+)"                            # of SRT and WebVTT files


# ---- files beside the clip

def _bytes(frame):
    return np.rint(np.clip(frame[..., :3].detach().float().cpu().numpy(), 0, 1) * 255).astype("u1")


def _free(folder, stem, ending):
    """The clip's own name, or with a further number if a file of an earlier clip has it."""
    path, n = folder / f"{stem}{ending}", 1
    while path.exists():
        n += 1
        path = folder / f"{stem}_{n}{ending}"
    return path


def _times(n, fps):
    """Whole milliseconds of each picture that add up to the clip's length."""
    ends = [round(1000 * i / fps) for i in range(n + 1)]
    return [max(1, b - a) for a, b in zip(ends, ends[1:])]


def save(what, movie, images, fps, audio=None, interrupt=lambda: None):
    """Writes it beside the finished clip `movie`. Returns a line for the node."""
    from PIL import Image
    folder, stem, n = movie.parent, movie.stem, len(images)
    if what == SOUND:
        if audio is None or not audio["waveform"].shape[-1]:
            return "no sound to save"
        path, rate = _free(folder, stem, ".wav"), int(audio["sample_rate"])
        x = audio["waveform"][0, :, :round(n / fps * rate)].detach().float().cpu().numpy()
        x = np.rint(np.clip(x, -1, 1) * (2 ** 23 - 1)).astype("<i4").T
        with wav.open(str(path), "wb") as out:
            out.setnchannels(x.shape[1])
            out.setsampwidth(3)
            out.setframerate(rate)
            out.writeframes(np.ascontiguousarray(x).view("u1").reshape(-1, 4)[:, :3].tobytes())
        return _line(path)
    if what == PICTURES:
        path = _free(folder, stem, "")
        path.mkdir()
        for i, frame in enumerate(images):
            interrupt()
            Image.fromarray(_bytes(frame)).save(path / f"{i + 1:05d}.png", compress_level=4)
        return f"{n} pictures in {path.name}"
    from .save import _encode, ffmpeg
    with tempfile.TemporaryDirectory(dir=folder) as work:            # so that a stopped or failed run leaves nothing half done
        path = Path(work) / f"clip.{what.lower()}"
        if what == GIF:
            h, w = images.shape[1:3]
            size = f"scale={WIDE}:-1:flags=lanczos," if w > WIDE else ""
            rate = ",fps=50" if fps > 50 else ""                     # browsers slow a faster GIF down
            _encode([ffmpeg(), "-nostdin", "-v", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{w}x{h}", "-framerate", f"{fps:.5f}", "-i", "pipe:0", "-filter_complex",
                     f"[0:v]{size}setsar=1{rate},split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle", "-loop", "0"], images, False, path, None, interrupt)
        else:
            def rows():
                for frame in images:
                    interrupt()
                    yield Image.fromarray(_bytes(frame))
            some = rows()
            next(some).save(path, "WEBP", save_all=True, append_images=some, duration=_times(n, fps), loop=0, quality=85, method=3)
        target = _free(folder, stem, path.suffix)
        os.replace(path, target)
    return _line(target)


def _line(path):
    size = path.stat().st_size
    return f"{path.name}, {size / 1e6:.2f} MB" if size >= 100_000 else f"{path.name}, {size / 1000:.1f} kB"


# ---- subtitles

def lines(text, seconds):
    """[(from, to, words)] in seconds. text: an SRT or WebVTT file, or one subtitle in each line: then they share the clip, the longer ones get more of it."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip("\ufeff \n")
    if "-->" in text:
        at = lambda some: sum(int(x or 0) * k for x, k in zip(some[:3], (3600, 60, 1))) + float("0." + some[3])
        found = re.findall(rf"{TIME}[ \t]*-->[ \t]*{TIME}[^\n]*\n(.*?)(?=\n[ \t]*\n|\Z)", text, re.S)
        return [(at(x[:4]), at(x[4:8]), re.sub(r"<[^>]+>|\{\\[^}]*\}", "", x[8]).strip()) for x in found if x[8].strip()]
    rows = [x.strip() for x in text.split("\n") if x.strip()]
    long = [len(x) + 8 for x in rows]
    ends = [seconds * sum(long[:i]) / max(1, sum(long)) for i in range(len(rows) + 1)]
    return list(zip(ends, ends[1:], rows))


def subtitled(images, fps, text):
    """(the pictures with these subtitles, lines for the node)"""
    from ..compare_node import lacks, letters
    some = lines(text, len(images) / fps)
    if not some:
        return images, ["no subtitles found in the text"]
    words = "\n".join(x for _, _, x in some)
    written, font = letters(words)
    table = {ord(a): b for a, b in zip("×−–—’‘“”…·→", ("x", "-", "-", "-", "'", "'", '"', '"', "...", "-", "->"))} if written != words else {}
    some, missing = [(a, b, x.translate(table)) for a, b, x in some], lacks(font(40), written)
    late = sum(a >= len(images) / fps for a, _, _ in some)
    return Subtitled(images, fps, some, font), [*([f"no font on this PC has {''.join(sorted(missing))[:20]}"] if missing else []), *([f"{late} of {len(some)} subtitles begin after the clip's end"] if late else [])]


def _drawn(words, width, height, font):
    """[h, w, 2] from 0 to 1: how white and how covered each pixel of a subtitle is, at most 88 % of the picture wide."""
    from PIL import Image, ImageDraw
    size = max(12, round(min(width * .052, height * .06) if width >= height else width * .055))
    f, out = font(size), []
    for row in words.split("\n"):
        now = ""
        for word in re.findall(r"\s*\S+", row):
            for bit in [word] if f.getlength(word.strip()) <= .88 * width else word:        # Chinese and Japanese have no spaces
                if now and f.getlength((now + bit).strip()) > .88 * width:
                    out.append(now.strip())
                    now = ""
                now += bit
        out.append(now.strip())
    edge, step = max(1, round(size / 11)), round(size * 1.28)
    high = min(height, step * len(out) + 2 * edge + size // 3)
    layers = []
    for border in (0, edge):
        picture = Image.new("L", (width, high))
        draw = ImageDraw.Draw(picture)
        for i, one in enumerate(out):
            draw.text((width / 2, edge + size + i * step), one, font=f, fill=255, anchor="ms", stroke_width=border)
        layers.append(np.asarray(picture, dtype="float32") / 255)
    return np.stack(layers, -1)


class Subtitled:
    """The pictures of a clip with subtitles in their lower part. One at a time, so a long clip needs no more RAM."""
    def __init__(self, images, fps, some, font):
        self.images, self.fps, self.some, self.shape, self.ndim, self.font = images, fps, some, (*images.shape[:3], 3), images.ndim, font

    def __len__(self):
        return len(self.images)

    def __iter__(self):
        import torch
        (_, H, W, _), known = self.shape, {}
        for i, frame in enumerate(self.images):
            words = "\n".join(x for a, b, x in self.some if a <= (i + .5) / self.fps < b)
            frame = frame[..., :3]
            if words:
                if words not in known:
                    known = {words: torch.from_numpy(_drawn(words, W, H, self.font))}
                drawn = known[words].to(frame)
                bottom = H - round(H * .06)
                top = max(0, bottom - len(drawn))
                drawn = drawn[len(drawn) - (bottom - top):]
                white, cover = drawn[..., :1], drawn[..., 1:]
                frame = frame.clone()
                frame[top:bottom] = frame[top:bottom] * (1 - cover) + white
            yield frame
