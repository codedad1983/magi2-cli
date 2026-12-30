"""An hour of computing must not be lost because decoding fails: video and sound go into a file in ComfyUI's output folder, which 'MAGI-2 Home Load Latent' reads.
ComfyUI's own 'Load Latent' reads the picture part of it as well. For the files of 'MAGI-2 Home Save Latent' see latent_file.py."""
import json
import logging
import os

import torch

from . import latent_file

log = logging.getLogger("MAGI-2 Home")
FOLDER = "latents"
NODE = "MAGI-2 Home Load Latent"


def _names():
    import folder_paths
    folder, saved, rescued = os.path.join(folder_paths.get_output_directory(), FOLDER), [], []
    for at, _, files in os.walk(folder):
        for file in files:
            path = os.path.join(at, file)
            if file.endswith(".latent") and os.path.isfile(path):    # a link that leads nowhere would hide the whole node
                about = latent_file.about(path)
                (saved if latent_file.KEY in about else rescued if "magi2" in about else []).append((os.path.getmtime(path), os.path.relpath(path, folder).replace(os.sep, "/")))
    return folder, [name for some in (saved, rescued) for _, name in sorted(some, reverse=True)]


def save(samples):
    """Samples -> path of the file."""
    import folder_paths
    from comfy.latent_formats import Wan22
    from safetensors.torch import save_file
    video, sound, fps, _ = samples
    folder, name, count, _, _ = folder_paths.get_save_image_path(FOLDER + "/MAGI-2", folder_paths.get_output_directory())
    path = os.path.join(folder, f"{name}_{count:05}_.latent")
    tensors = {"latent_tensor": Wan22().process_out(video.float().cpu()[None]).contiguous(), "latent_format_version_0": torch.tensor([]), "magi2_sound": sound.float().cpu().contiguous()}
    own = getattr(samples, "own", None)
    if own:
        tensors.update(magi2_own=own.wave.contiguous(), magi2_own_latent=own.latent.contiguous())
        own = dict(rate=own.rate, before=own.before)
    save_file(tensors, path, metadata={"magi2": json.dumps(dict(fps=float(fps), still=getattr(samples, "still", 0), lead=getattr(samples, "lead", 0), own=own))})
    return path


def _found(name):
    folder, names = _names()
    if name not in names:
        raise FileNotFoundError(f"{name} is not in {folder}. Refresh the page and choose another clip.")
    return folder, latent_file.KEY in latent_file.about(os.path.join(folder, name))


def load(name):
    """Name of a clip whose decoding failed -> Samples."""
    from comfy.latent_formats import Wan22
    from safetensors import safe_open
    from .alisson import Own, Samples
    folder, _ = _found(name)
    with safe_open(os.path.join(folder, name), "pt") as f:
        about = json.loads(f.metadata()["magi2"])
        own = about.get("own")
        if own:
            own = Own(f.get_tensor("magi2_own"), own["rate"], own["before"], f.get_tensor("magi2_own_latent"))
        elif "own" not in about:
            log.info("%s was saved by an older version. If the clip has a sound of your own, 'Decode' can't give back the original.", name)
        clip = Samples.of(Wan22().process_in(f.get_tensor("latent_tensor"))[0], f.get_tensor("magi2_sound"), about["fps"], still=about["still"], lead=about["lead"], own=own)
        clip.blended = about["still"] == 3 and "own" not in about    # from 2.2.0
        return clip


class Rescue:
    """with Rescue(samples, risky): decoding. An error saves the clip and says how to go on. risky: the RAM is so short that the system may end ComfyUI without
    an error, so the clip is saved before and the file removed afterwards."""
    def __init__(self, samples, risky=False):
        self.samples, self.risky, self.path = samples, risky, None

    def _save(self):
        try:
            self.path = save(self.samples)
        except Exception as e:                                         # the first error matters more
            log.warning("The clip could not be saved: %s", e)

    def __enter__(self):
        if self.risky:
            self._save()
            if self.path:
                log.info("Little RAM is free, so the clip was saved before decoding: %s. The file is removed when decoding has worked.", self.path)
        return self

    def __exit__(self, kind, error, trace):
        from comfy.model_management import InterruptProcessingException
        if error is None:
            if self.path:
                os.remove(self.path)
            return False
        if isinstance(error, Exception) and not isinstance(error, InterruptProcessingException):
            if self.path is None:
                self._save()
            if self.path:
                raise RuntimeError(f"Decoding failed: {error}\nThe clip is not lost. It was saved as {self.path}. To decode it later, connect '{NODE}' to 'MAGI-2 Home Decode'.") from error
        return False


class MAGI2HomeLoadLatent:
    CATEGORY = "MAGI-2 Home"
    RETURN_TYPES = ("MAGI2_SAMPLES", "LATENT")
    RETURN_NAMES = ("samples", "latent")
    OUTPUT_IS_LIST = (True, False)                                   # samples: the clips of a batch, one by one, as from the sampler
    OUTPUT_TOOLTIPS = ("Video and sound, for 'MAGI-2 Home Decode', 'MAGI-2 Home Refiner' and the decoders of other MAGI-2 packs.", "Video and sound, for a sampler: to change the clip with denoise below 1, or to do the steps that are missing.")
    FUNCTION = "load"
    DESCRIPTION = "Loads clips from 'MAGI-2 Home Save Latent', and those that Decode saved because it failed."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"file": (_names()[1], {"tooltip": f"From the folder output/{FOLDER}, the newest first. Clips whose decoding failed come last."})}}

    @classmethod
    def IS_CHANGED(cls, file):
        path = os.path.join(_names()[0], file)
        return os.path.getmtime(path) if os.path.isfile(path) else ""

    def load(self, file):
        folder, whole = _found(file)
        if not whole:
            clip = load(file)
            return [clip], latent_file.together([clip])
        latent = latent_file.read(os.path.join(folder, file))
        if not latent_file.fits(latent):
            return [None], latent                                     # without sound, as from the sampler
        from ..nodes import _samples
        return _samples(latent), latent
