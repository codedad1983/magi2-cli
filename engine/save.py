"""Write one ComfyUI image batch as a movie. Only one frame at a time goes through the pipe."""
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import numpy as np


CODECS = ["H.264", "H.265", "ProRes"]
QUALITY = {"small": (26, 0), "normal": (22, 1), "high": (18, 2), "very high": (14, 3)}
DISCORD = 10_000_000


def ffmpeg():
    binary = shutil.which("ffmpeg")
    if binary:
        return binary
    try:
        from imageio_ffmpeg import get_ffmpeg_exe
        return get_ffmpeg_exe()
    except (ImportError, RuntimeError) as error:
        raise RuntimeError("Save Clip needs FFmpeg, and this PC has none. Run pip install imageio-ffmpeg with ComfyUI's Python and restart ComfyUI. Or use ComfyUI's 'Save Video', which needs none.") from error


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


def _encode(command, images, deep, path, limit, interrupt):
    # stderr goes to a file so even a long encoder message cannot block the input pipe.
    with tempfile.TemporaryFile() as errors, subprocess.Popen(
        [*command, str(path)], stdin=subprocess.PIPE, stderr=errors,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    ) as child:
        complete = False
        try:
            for index, frame in enumerate(images):
                interrupt()
                if limit and index % 8 == 0 and path.exists() and path.stat().st_size > limit:
                    child.kill()
                    return False
                rgb = frame[..., :3].detach().float().cpu().numpy()
                pixels = np.clip(rgb, 0, 1)
                pixels *= 65535 if deep else 255
                np.rint(pixels, out=pixels)
                child.stdin.write(pixels.astype("<u2" if deep else "u1", order="C"))
            child.stdin.close()
            complete = True
        except BrokenPipeError:
            pass
        except BaseException:
            child.kill()
            raise
        if child.wait() or not complete:
            errors.seek(0)
            raise RuntimeError("FFmpeg could not write the clip. Set codec to H.264 and ten_bit off, or use ComfyUI's 'Save Video'. FFmpeg says:\n"
                               + errors.read(2000).decode("utf-8", "replace"))
    return not limit or path.stat().st_size <= limit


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
            os.replace(movie, target)
            return target
        except BaseException:
            target.unlink(missing_ok=True)
            raise


def save(folder, images, fps, audio=None, codec="H.264", quality="high", ten_bit=False, sound="AAC",
         fits_discord=False, filename_prefix="MAGI-2", metadata=None, interrupt=lambda: None):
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
    options = ["-c:v", encoder, "-pix_fmt", "+" + pixel_format]
    if codec == "H.265":
        options += ["-tag:v", "hvc1", "-x265-params", "log-level=error"]
    folder = Path(folder).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as private, tempfile.TemporaryDirectory(dir=folder) as work:
        command = [ffmpeg(), "-nostdin", "-xerror", "-v", "error", "-y", "-f", "rawvideo",
                   "-pixel_format", "rgb48le" if deep else "rgb24", "-video_size", f"{width}x{height}",
                   "-framerate", str(Fraction(fps).limit_denominator(100000)), "-i", "pipe:0"]
        track = _sound(Path(private) / "audio", audio, len(images) / fps, notes)
        command += track
        if metadata:
            tags = Path(private) / "tags"
            _metadata(tags, metadata)
            command += ["-f", "ffmetadata", "-i", str(tags), "-map_metadata", "2" if track else "1"]
        command += ["-map", "0:v"]
        if track:
            command += ["-map", "1:a"]
            command += ["-c:a", "alac", "-sample_fmt", "s32p"] if sound == "lossless" else ["-c:a", "aac", "-b:a", "128k" if fits_discord else "192k"]
        command += ["-vf", f"pad=ceil(iw/2)*2:ceil(ih/2)*2,scale=out_color_matrix=bt709,format={pixel_format}",
                    "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                    *options, "-movflags", "use_metadata_tags+faststart", "-f", extension]
        trial, best = Path(work) / "trial", Path(work) / "best"

        def attempt(value, limit=DISCORD if fits_discord else None):
            setting = ["-profile:v", str(profile)] if prores else ["-crf", str(value)]
            if _encode(command + setting, images, deep, trial, limit, interrupt):
                os.replace(trial, best)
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
        path = _publish(best, folder, filename_prefix, extension)
    details = ["Proxy", "LT", "422", "HQ"][profile] if prores else f"CRF {crf}"
    size = path.stat().st_size
    label = f"{size / 1e6:.2f} MB" if size >= 100_000 else f"{size / 1000:.1f} kB"
    return path, f"{codec} {details} · {10 if deep else 8} bit · {label}" + "".join(f" · {one}" for one in notes)
