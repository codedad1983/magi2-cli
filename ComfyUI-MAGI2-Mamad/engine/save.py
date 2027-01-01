"""Write one ComfyUI image batch as a movie. Only one frame at a time goes through the pipe."""
from fractions import Fraction
import json
import logging
import math
import os
from pathlib import Path
import queue
import re
import shutil
import subprocess
import tempfile
import threading

import numpy as np

from . import film, system


log = logging.getLogger("MAGI-2 Home")
CODECS = ["H.264", "H.265", "ProRes"]
QUALITY = {"small": (26, 0), "normal": (22, 1), "high": (18, 2), "very high": (14, 3)}
DISCORD = 10_000_000


# The card's own encoders: NVIDIA, AMD, Intel. The number is the CRF of the processor's encoder.
CARD = (("nvenc", lambda q: ["-preset", "p7", "-tune", "hq", "-rc", "vbr", "-cq", str(q), "-b:v", "0", "-spatial-aq", "1"]),
        ("amf", lambda q: ["-quality", "quality", "-rc", "cqp", "-qp_i", str(q), "-qp_p", str(q)]),
        ("qsv", lambda q: ["-preset", "veryslow", "-global_quality", str(q)]))
_works = {}


class NoFFmpeg(RuntimeError):
    """This PC has none."""


class Refused(RuntimeError):
    """FFmpeg could not write it this way."""


def ffmpeg():
    binary = shutil.which("ffmpeg")
    if binary:
        return binary
    try:
        from imageio_ffmpeg import get_ffmpeg_exe
        return get_ffmpeg_exe()
    except (ImportError, RuntimeError) as error:
        raise NoFFmpeg("Save Clip needs FFmpeg, and this PC has none. Run pip install imageio-ffmpeg with ComfyUI's Python and restart ComfyUI. Or use ComfyUI's 'Save Video', which needs none.") from error


def _metadata(path, metadata):
    # A workflow can exceed the command-line length on Windows and Linux.
    with path.open("w", encoding="utf-8", newline="\n") as out:
        out.write(";FFMETADATA1\n")
        for key in ("prompt", "workflow", "magi2"):
            if key in metadata:
                value = json.dumps(metadata[key], ensure_ascii=False, separators=(",", ":"))
                escaped = re.sub(r"([\\=;#])", r"\\\1", value)
                out.write(f"{key}={escaped}\n")


def _sound(path, audio, seconds, notes):
    if audio is None:
        return []
    wave, rate = audio["waveform"], int(audio["sample_rate"])
    if wave.ndim != 3 or not wave.shape[0] or not wave.shape[1] or rate <= 0:
        raise ValueError("What is connected to audio is no sound. Connect audio of 'MAGI-2 Home Decode', or leave audio open.")
    if len(wave) > 1:
        notes.append(f"the first of {len(wave)} sounds")
    wave = wave[0, :, :round(seconds * rate)]
    if len(wave) > 2:
        from .references import stereo
        notes.append(f"{len(wave)} channels mixed down to stereo")
        wave = stereo(wave.float())
    if not wave.shape[-1]:
        return []
    np.ascontiguousarray(wave.detach().float().cpu().numpy().T, dtype="<f4").tofile(path)
    return ["-f", "f32le", "-ar", str(rate), "-ac", str(len(wave)), "-i", str(path)]


FULL = "The disk with {} is full, so the clip was not saved. Free some space and press Run again without changing anything: as long as ComfyUI still has the clip, only saving is repeated."


def _full(folder):
    """Whether so little is free that a failed clip needs no other explanation."""
    try:
        return shutil.disk_usage(folder).free < 20e6
    except OSError:
        return False


def _pixels(images, deep):
    """The frames as whole numbers, in small groups, each ready for FFmpeg."""
    if film.waiting(images):
        yield from images.pieces(deep)
        return
    for frame in images:
        yield film.depth(frame, deep) if isinstance(frame, np.ndarray) else film.numbers(frame[..., :3].detach(), deep)


class _Pipe(threading.Thread):
    """Hands the frames to FFmpeg, while the next ones are decoded or converted. It never holds more than a few groups."""
    def __init__(self, stdin):
        super().__init__(daemon=True, name="magi2-save")
        self.stdin, self.ready, self.broken = stdin, queue.Queue(3), False
        self.start()

    def run(self):
        while (some := self.ready.get()) is not None:
            if not self.broken:
                try:
                    self.stdin.write(some)
                except (OSError, ValueError):                        # FFmpeg has ended. Its own message says why
                    self.broken = True
        try:
            self.stdin.close()
        except OSError:
            self.broken = True

    def end(self):
        self.ready.put(None)
        self.join()


def _start(command, errors):
    # stderr goes to a file so even a long encoder message cannot block the input pipe.
    return subprocess.Popen(command, stdin=subprocess.PIPE, stderr=errors, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def _encode(command, images, deep, path, limit, interrupt):
    with tempfile.TemporaryFile() as errors, _start([*command, str(path)], errors) as child:
        pipe, index = _Pipe(child.stdin), 0
        pixels = _pixels(images, deep)
        try:
            for some in pixels:
                interrupt()
                if limit and index % 8 == 0 and path.exists() and path.stat().st_size > limit:
                    child.kill()
                    return False
                if pipe.broken:
                    break
                pipe.ready.put(np.ascontiguousarray(some))
                index += 1
        except BaseException:
            child.kill()
            raise
        finally:
            pixels.close()
            pipe.end()
        if child.wait() or pipe.broken:
            _complain(errors, path)
    return not limit or path.stat().st_size <= limit


def _complain(errors, path):
    if _full(path.parent):
        raise RuntimeError(FULL.format(path.parent.parent))
    errors.seek(0)
    raise Refused("FFmpeg could not write the clip. Use ComfyUI's 'Save Video'. FFmpeg says:\n"
                       + errors.read(2000).decode("utf-8", "replace"))


def _tagged(movie, tags, into, extension, options):
    """The finished movie once more, not encoded again, with what is known only at its end: the time it took."""
    command = [ffmpeg(), "-nostdin", "-xerror", "-v", "error", "-y", "-i", str(movie), "-f", "ffmetadata", "-i", str(tags), "-map", "0", "-map_metadata", "1", "-c", "copy",
               *options, "-movflags", "use_metadata_tags+faststart", "-f", extension, str(into)]
    with tempfile.TemporaryFile() as errors, _start(command, errors) as child:
        child.stdin.close()
        if child.wait():
            _complain(errors, into)


def _on_card(codec, deep, width, height, crf):
    """(FFmpeg's options, pixel format) for the first of the card's encoders that takes this size and format. None: there is none. Tried once with a few black pictures."""
    name, form = {"H.264": "h264", "H.265": "hevc"}.get(codec), "p010le" if deep else "yuv420p"
    for maker, options in CARD if name else ():
        form = "nv12" if maker != "nvenc" and not deep else form
        chosen, key = ["-c:v", f"{name}_{maker}", *options(crf)], (name, maker, form, width, height)
        if key not in _works:
            try:
                _works[key] = not subprocess.run([ffmpeg(), "-nostdin", "-v", "error", "-f", "lavfi", "-i", f"color=black:size={width + width % 2}x{height + height % 2}:rate=25", "-frames:v", "3",
                                                  "-vf", f"format={form}", *chosen, "-f", "null", "-"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                                 timeout=20, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).returncode
            except (OSError, subprocess.TimeoutExpired):
                _works[key] = False
        if _works[key]:
            return chosen, form
    return None


def _fit(attempt):
    """Smaller CRF gives a sharper picture. Keep the last successful file during the search."""
    low, high, best = 1, 51, None
    crf = 16
    while low <= high:
        if attempt(crf):
            best, high = crf, crf - 1
        else:
            low = crf + 1
        crf = (low + high) // 2
    return best                                                      # None: even the smallest file is too large


def _plain(prefix):
    """A name that every system takes, always inside the output folder: everything else becomes _."""
    name = re.sub(r"[^\w .-]", "_", prefix).encode("utf-8", "ignore")[:200].decode("utf-8", "ignore").strip(" .") or "MAGI-2"        # Linux takes 255 bytes per name
    return "_" + name if re.match(r"(?i)(con|prn|aux|nul|com[1-9]|lpt[1-9]) *(\.|$)", name) else name


def _publish(movie, folder, prefix, extension):
    number = 1
    while True:
        target = folder / f"{prefix}_{number:05d}.{extension}"
        try:
            target.touch(exist_ok=False)
        except FileExistsError:
            number += 1
            continue
        try:
            system.replace(movie, target)
            return target
        except BaseException:
            target.unlink(missing_ok=True)
            raise


def save(folder, images, fps, audio=None, codec="H.264", ten_bit=False, card=False, **how):
    """write(), and where FFmpeg refuses or is missing, a simpler way: a clip that took minutes is not lost over a codec. Then the line under the node says what it became."""
    how["audio"], ways = audio, [dict(codec=codec, ten_bit=ten_bit, card=card)]
    if (codec, ten_bit, card) != ("H.264", False, False):
        ways.append(dict(codec="H.264", ten_bit=False, card=False))
    why = None
    for way in ways:
        try:
            path, details = write(folder, images, fps, **way, **how)
            return path, details + (f" · {codec}{' with 10 bit' if ten_bit and codec != 'ProRes' else ''} did not work here" if why else "")
        except NoFFmpeg as e:
            why = e
            break
        except Refused as e:
            why = e
            log.warning("Save Clip: %s", e)
    try:
        return _without_ffmpeg(folder, images, fps, **how)
    except (ImportError, OSError, ValueError, RuntimeError) as e:    # PyAV's own errors are among these
        if _full(folder):
            raise RuntimeError(FULL.format(folder)) from None
        log.warning("Save Clip: PyAV could not write the clip either: %s: %s", type(e).__name__, e)
        raise why


def _without_ffmpeg(folder, images, fps, audio=None, filename_prefix="MAGI-2", metadata=None, interrupt=lambda: None, **others):
    """H.264 and AAC by PyAV, which every ComfyUI has."""
    from . import join
    folder, rate = Path(folder).resolve(), Fraction(fps).limit_denominator(100000)
    folder.mkdir(parents=True, exist_ok=True)
    height, width = images.shape[1:3]
    wave, heard = None, 0
    with tempfile.TemporaryDirectory(dir=folder) as work:
        notes, raw = ["written without FFmpeg, which this PC lacks or which failed"], Path(work) / "sound"
        if _sound(raw, audio, len(images) / fps, notes):
            heard, channels = int(audio["sample_rate"]), min(2, audio["waveform"].shape[1])
            wave = np.broadcast_to(np.fromfile(raw, "<f4").reshape(-1, channels).T, (2, raw.stat().st_size // 4 // channels))
        movie = Path(work) / "best.mp4"
        out = join.Writer(str(movie), rate, heard, join.HIGH, size=(width + width % 2, height + height % 2))
        try:
            for name, value in ((metadata() if callable(metadata) else metadata) or {}).items():
                if name in ("prompt", "workflow", "magi2"):
                    out.out.metadata[name] = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
            if wave is not None:
                out.sound(wave)
            for some in _pixels(images, False):
                interrupt()
                for frame in some if some.ndim == 4 else [some]:
                    out.picture(np.pad(frame, ((0, height % 2), (0, width % 2), (0, 0)), "edge"))
            out.close()
        except BaseException:
            out.out.close()
            raise
        path = _publish(movie, folder, _plain(filename_prefix), "mp4")
    return path, f"H.264 CRF 14 · 8 bit · {path.stat().st_size / 1e6:.2f} MB" + "".join(f" · {one}" for one in notes)


def write(folder, images, fps, audio=None, codec="H.264", quality="high", ten_bit=False, sound="AAC",
         fits_discord=False, filename_prefix="MAGI-2", metadata=None, interrupt=lambda: None, card=False):
    """metadata: a dict, or a function that gives it when the clip is written. card: the card's own encoder, where there is one."""
    filename_prefix, notes = _plain(filename_prefix), []
    if images.ndim != 4 or images.shape[-1] not in (3, 4) or min(images.shape) < 1:
        raise ValueError("Save Clip got no pictures. Connect images of 'MAGI-2 Home Decode'.")
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("Save Clip needs more than 0 frames per second. Connect fps of 'MAGI-2 Home Decode'.")
    if fits_discord:
        codec, ten_bit, sound = "H.264", False, "AAC"
    prores = codec == "ProRes"
    extension = "mov" if prores else "mp4"
    deep = prores or ten_bit
    encoder = {"H.264": "libx264", "H.265": "libx265", "ProRes": "prores_ks"}[codec]
    crf, profile = QUALITY[quality]
    height, width = images.shape[1:3]
    pixel_format = "yuv422p10le" if prores else "yuv420p10le" if deep else "yuv420p"
    own = _on_card(codec, deep, width, height, crf) if card and not fits_discord and not prores else None
    if own:
        pixel_format = own[1]
    elif card:
        notes.append("written by the processor" + ("" if prores or fits_discord else ": no encoder on the card takes this"))
    options = [*(own[0] if own else ["-c:v", encoder]), "-pix_fmt", "+" + pixel_format]
    if codec == "H.265":
        options += ["-tag:v", "hvc1"] + ([] if own else ["-x265-params", "log-level=error"])
    folder = Path(folder).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as private, tempfile.TemporaryDirectory(dir=folder) as work:
        command = [ffmpeg(), "-nostdin", "-xerror", "-v", "error", "-y", "-f", "rawvideo",
                   "-pixel_format", "rgb48le" if deep else "rgb24", "-video_size", f"{width}x{height}",
                   "-framerate", str(Fraction(fps).limit_denominator(100000)), "-i", "pipe:0"]
        track = _sound(Path(private) / "audio", audio, len(images) / fps, notes)
        command += track
        tags, late = Path(private) / "tags", metadata if callable(metadata) else None
        if metadata and not late:
            _metadata(tags, metadata)
            command += ["-f", "ffmetadata", "-i", str(tags), "-map_metadata", "2" if track else "1"]
        command += ["-map", "0:v"]
        if track:
            command += ["-map", "1:a"]
            command += ["-c:a", "alac", "-sample_fmt", "s32p"] if sound == "lossless" else ["-c:a", "aac", "-b:a", "128k" if fits_discord else "192k"]
        command += ["-vf", f"pad=ceil(iw/2)*2:ceil(ih/2)*2,scale=out_color_matrix=bt709,format={pixel_format}",
                    "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                    *options, *([] if late else ["-movflags", "use_metadata_tags+faststart"]), "-f", extension]
        trial, best = Path(work) / "trial", Path(work) / "best"

        def attempt(value, limit=DISCORD if fits_discord else None):
            setting = [] if own else ["-profile:v", str(profile)] if prores else ["-crf", str(value)]
            try:
                small_enough = _encode(command + setting, images, deep, trial, limit, interrupt)
            except film.Again as e:
                log.info("Save Clip: the clip is decoded as a whole: %s", e)
                small_enough = _encode(command + setting, images.whole(), deep, trial, limit, interrupt)
            if small_enough:
                system.replace(trial, best)
                return True
            trial.unlink()
            return False

        best_crf = _fit(attempt) if fits_discord else None
        if best_crf is None:
            attempt(crf, None)
            if fits_discord:
                notes.append("too long or too large for Discord's 10 MB")
        else:
            crf = best_crf
        interrupt()
        if late:
            found = late()
            _metadata(tags, found or {})
            _tagged(best, tags, trial, extension, ["-tag:v", "hvc1"] if codec == "H.265" else [])
            system.replace(trial, best)
        path = _publish(best, folder, filename_prefix, extension)
    details = ["Proxy", "LT", "422", "HQ"][profile] if prores else f"{quality}, by the card" if own else f"CRF {crf}"
    size = path.stat().st_size
    label = f"{size / 1e6:.2f} MB" if size >= 100_000 else f"{size / 1000:.1f} kB"
    return path, f"{codec} {details} · {10 if deep else 8} bit · {label}" + "".join(f" · {one}" for one in notes)
