"""The optional node between a sampler and 'MAGI-2 Home Decode' that makes a finished clip twice as large and twice as smooth."""
import logging
import os
import time

from .engine import download
from .engine.alisson import Samples
from .nodes import AUTO, _embeddings, _empty_card, _roots, _samples, _say, _texts, encode_prompts

log = logging.getLogger("MAGI-2 Home")
FILES = [download.REFINER[key] for key in ("refiner_bf16", "refiner_int8")]                    # auto takes the first that is there
LORA = download.REFINER["refiner_lora"]
SIZES, PLAIN, SAME = ("about 2.1 times", "2 times"), "plain prompt", "as in the sampler"
_kept = {}                                                           # the last prompts, encoded: another seed needs no second encoding


def _installed():
    """Name -> path of the refiner's files."""
    import folder_paths
    found = {}
    for name in folder_paths.get_filename_list("diffusion_models"):
        if "refiner" in name.lower() and "magi" in name.lower() and name.endswith(".safetensors") and "-of-" not in name:
            found[name.replace("\\", "/")] = folder_paths.get_full_path("diffusion_models", name)
    for root in _roots():
        for path in sorted([*root.glob("*refiner*.safetensors"), *root.glob("*refiner*/*refiner*.safetensors")]):
            found.setdefault(path.relative_to(root).as_posix(), str(path))
    return {name: path for name, path in found.items() if path and "1step" not in name}


def _where(file, kind):
    import folder_paths
    return os.path.join(folder_paths.get_folder_paths(kind)[0], *file.path.split("/")[-2:])


def _model(name):
    found = _installed()
    if name != AUTO:
        if name in found:
            return found[name]
        raise FileNotFoundError(f"{name} was not found. Refresh the page and choose again.")
    known = {name.split("/")[-1]: path for name, path in found.items()}
    best = next((known[n] for n in (f.name for f in FILES) if n in known), None) or next(iter(found.values()), None)
    if best is None:
        small, large = FILES[1], FILES[0]
        raise FileNotFoundError(f"The refiner was not found. Download it ({download.gb(small.size)}) from {download.link(small)} and save it as {_where(small, 'diffusion_models')}, then refresh the page. "
                                f"Its unpacked version: {download.link(large)} ({download.gb(large.size)}).")
    return best


def _lora():
    import folder_paths
    names = [n for n in folder_paths.get_filename_list("loras") if "refiner" in n.lower() and "1step" in n.lower()]
    path = next((folder_paths.get_full_path("loras", n) for n in names), None) or next((str(p) for root in _roots() for p in sorted(root.glob("**/refiner*1step*/adapters.pt"))), None)
    if path is None:
        raise FileNotFoundError(f"The refiner's LoRA for one step was not found. Download it ({download.gb(LORA.size)}) from {download.link(LORA)} and save it as {_where(LORA, 'loras')}, then refresh the page.")
    return path


def _prompts(text):
    """The user's words of every clip, or None where the wire doesn't hold them."""
    words = (text.get("prompts") or [text.get("prompt")]) if hasattr(text, "get") else [None]
    return list(words) if any(words) else None


class MAGI2HomeRefiner:
    CATEGORY = "MAGI-2 Home"
    RETURN_TYPES = ("MAGI2_SAMPLES",)
    RETURN_NAMES = ("samples",)
    OUTPUT_TOOLTIPS = ("The larger clips, for 'MAGI-2 Home Decode'.",)
    FUNCTION = "refine"
    INPUT_IS_LIST, OUTPUT_IS_LIST = True, (True,)
    DESCRIPTION = "Makes a finished clip about twice as large, with twice the frames, in one step: 896 x 512 at 12.5 fps becomes 1920 x 1088 at 25 fps. The sound stays. Connect it between the sampler and 'MAGI-2 Home Decode'."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "samples": ("MAGI2_SAMPLES,LATENT", {"tooltip": "Video and sound from the sampler. Either of its outputs fits."}),
            "positive": ("CONDITIONING,MAGI2_COND,MAGI2_TEXT", {"tooltip": "The same text as for the sampler."}),
            "refiner": ([AUTO, *_installed()], {"default": AUTO, "tooltip": "From models/diffusion_models/magi2_refiner. auto: BF16 if it is there, otherwise INT8."}),
            "size": (list(SIZES), {"default": SIZES[0], "tooltip": "about 2.1 times: the sizes that the refiner learned, 896 x 512 becomes 1920 x 1088."}),
            "seed": ("INT", {"default": 42, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True, "tooltip": "The random numbers of the details."}),
        }, "optional": {
            "noise": ("INT", {"default": 220, "min": 1, "max": 998, "advanced": True, "tooltip": "How much is drawn anew. The refiner learned 220. Less stays closer to the clip."}),
            "text": ([PLAIN, SAME], {"default": PLAIN, "advanced": True, "tooltip": f"{PLAIN}: the prompt is encoded once more, in the form that the refiner learned. {SAME}: saves these seconds."}),
            "seconds_at_once": ("FLOAT", {"display_name": "seconds_at_once (0: auto)", "default": 0.0, "min": 0.0, "max": 10000.0, "step": 0.5, "advanced": True, "tooltip": "How many seconds of the clip are computed together. 0: auto, the whole clip if the card has room, otherwise parts that overlap."}),
        }, "hidden": {"node_id": "UNIQUE_ID"}}

    @classmethod
    def VALIDATE_INPUTS(cls, refiner):
        try:
            _model(refiner[0] if isinstance(refiner, list) else refiner)
            _lora()
        except FileNotFoundError as e:
            return str(e)
        return True

    def refine(self, samples, positive, refiner, size, seed, noise=(220,), text=(PLAIN,), seconds_at_once=(0.,), node_id=(None,)):
        import torch
        from comfy.utils import ProgressBar
        from .engine import refiner as R
        from .engine.give_back import give_back, make_room
        from .engine.loader import fewer_threads
        from .engine.settings import free_ram_gb, not_tested
        say = _say(node_id[0])
        given, clips, sizes = [c for s in samples for c in _samples(s)], [], []
        weights = R.Weights(_model(refiner[0]), _lora())             # a wrong file shows before the text is encoded
        for video, *_ in given:
            sizes.append(R.larger(video.shape[3] * 16, video.shape[2] * 16, size[0] == SIZES[1]))
        fast = sorted({fps for video, _, fps, _ in given if video.shape[1] > 1 and abs(fps - 12.5) > .01})
        if fast:
            not_tested(f"The refiner learned to go from 12.5 to 25 fps. This clip goes from {' and '.join(f'{f:g}' for f in fast)} to {' and '.join(f'{2 * f:g}' for f in fast)} fps.")

        # the RAM that our sampler keeps for the next clip: given back if the tokens of this one, or the frames that Decode makes of it, need it
        pixels = max(w * h * (8 * v.shape[1] - 7) for (v, *_), (w, h) in zip(given, sizes))
        after = pixels * 3 * 4 / 1e9                                 # GB of the frames
        need = max(2 * after, min(pixels / 1024 * 5 * 4096 / 1e9, 24)) + 6
        if free_ram_gb() < need:
            give_back()
        mm = _empty_card()
        with fewer_threads():
            words = self._words(positive, text[0], node_id[0])
            mm = _empty_card()
            device, start = mm.get_torch_device(), time.time()
            make_room(mm, max(R.most(v, w, h) for (v, *_), (w, h) in zip(given, sizes)), device)      # experts that stay on the card for the next clip
            bar = ProgressBar(1000 * len(given), node_id=node_id[0])
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            try:
                for i, (clip, (width, height)) in enumerate(zip(given, sizes)):
                    video, sound, fps, stats = clip
                    out = R.refine(video, words[i % len(words)], weights, width, height, seed[0] + i, device, noise[0], mm.throw_exception_if_processing_interrupted,
                                   lambda done, total, i=i: bar.update_absolute(i * 1000 + done * 1000 // total), say, ram=(free_ram_gb() - after - 4) * 1e9, most=round(max(0, seconds_at_once[0]) * fps * 2 / 4))
                    frames = out.shape[1] > 1                        # a still stays a still
                    clips.append(Samples.of(out, sound, fps * 2 if frames else fps, stats, still=max(0, clip.still * 2 - 1) if frames else clip.still, lead=clip.lead * 2, own=clip.own))
            finally:
                mm.soft_empty_cache()
        most = f", {torch.cuda.max_memory_allocated(device) / 1e9:.1f} GB of the card" if device.type == "cuda" else ""
        say(f"Refined to {' and '.join(dict.fromkeys(f'{w} x {h}' for w, h in sizes))} at {' and '.join(dict.fromkeys(f'{c[2]:g}' for c in clips))} fps in {time.time() - start:.0f} s{most}")
        return (clips,)

    @staticmethod
    def _words(positive, form, node_id):
        """[tokens, 5120] of every prompt"""
        from .engine.settings import note
        prompts = [p for one in positive for p in _prompts(one) or [None]]
        if form == PLAIN and None in prompts:
            note("This text doesn't say what the prompt was, so the refiner gets it as the sampler did. 'MAGI-2 Home Text Encode' tells the prompt.")
        elif form == PLAIN:
            from .engine.refiner import words
            from .engine.text import MODEL, WIDTH, _qwen
            key = _texts()[0], *prompts
            if key not in _kept:
                tokenizer = _qwen()[0].Qwen35Tokenizer(embedding_size=WIDTH, embedding_key=MODEL).tokenizer
                texts = encode_prompts(key[0], [words(tokenizer, p) for p in prompts], node_id)
                _kept.clear()
                _kept[key] = texts
            return _kept[key]
        return [t for one in positive for t in _embeddings(one)]


NODE_CLASS_MAPPINGS = {"MAGI2HomeRefiner": MAGI2HomeRefiner}
NODE_DISPLAY_NAME_MAPPINGS = {"MAGI2HomeRefiner": "MAGI-2 Home Refiner"}
