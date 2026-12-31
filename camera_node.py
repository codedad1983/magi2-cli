"""'MAGI-2 Home Camera Move': a picture, or a finished clip, and a move become a rough video. The clip begins with it under a lot of noise: its camera stays, everything fine is made new."""
import logging
import os
import uuid
from fractions import Fraction

import numpy as np

from .engine import camera as C, continued, improve as M
from .engine.settings import SetupError
from .improve_node import KEEP, NEW, MAGI2HomeImprove
from .prompt_node import CAMERA_MOVES

log = logging.getLogger("MAGI-2 Home")
WHITE, BLACK = "white is near", "black is near"
SEEN = 320                                                           # pixels of the preview's longer side
NEEDS_VAE = "Camera Move: for the output latent, add 'Load VAE', choose wan2.2_vae.safetensors and connect it to vae."


def preview(frames, fps):
    """The rough video as a small moving picture in the node."""
    import folder_paths
    from PIL import Image
    folder, name = folder_paths.get_temp_directory(), f"magi2_camera_{uuid.uuid4().hex[:12]}.webp"
    os.makedirs(folder, exist_ok=True)
    h, w = frames.shape[1:3]
    scale = min(1, SEEN / max(h, w))
    small = [Image.fromarray(x).resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.BILINEAR) for x in frames]
    small[0].save(os.path.join(folder, name), save_all=True, append_images=small[1:], duration=round(1000 / fps), loop=0, quality=70, method=0)
    return {"images": [{"filename": name, "subfolder": "", "type": "temp"}], "animated": (True,)}


def taken(video, fps, seconds, latent, width, height):
    """A finished clip -> (its frames at `fps` and at the size of the rough video, [n, H, W, 3] in 8 bits; its sound as [wave, rate], or [])."""
    from .engine.inputs import fitted
    video, heard, out, seen = continued.steady(video), [], [], 0
    rate = float(video.get_frame_rate() if hasattr(video, "get_frame_rate") else video.get_components().frame_rate)
    for x in continued.pieces(video, heard):                         # to the end: only then the sound is there
        if not out:
            W, H = C.size_for(x.shape[2], x.shape[1], width, height, C.most_for(True, latent, width, height))
        while len(out) < max(1, round(seconds * fps)) and round(len(out) * rate / fps) < seen + len(x):
            i = round(len(out) * rate / fps) - seen
            out.append((fitted(x[i:i + 1].float(), W, H, "crop")[0].clamp(0, 1) * 255 + .5).byte().numpy())
        seen += len(x)
    if not out:
        raise SetupError("The clip has no pictures. Choose another file, or check what is connected to `picture`.")
    return np.stack(out), heard


class MAGI2HomeCameraMove:
    CATEGORY = "MAGI-2 Home"
    EXPERIMENTAL = True
    OUTPUT_NODE = True                                               # so that the move can be seen without the clip
    RETURN_TYPES = ("VIDEO", "STRING", "LATENT")
    RETURN_NAMES = ("rough_video", "prompt", "latent")
    OUTPUT_TOOLTIPS = ("The move as a rough video. Workflows from before 2.9.5 connect it to 'MAGI-2 Home References'.", "Your prompt with the camera in it, for 'MAGI-2 Home Text Encode'.",
                       "For latent_image of 'MAGI-2 Home Sampler', in place of 'MAGI-2 Home Empty Latent'. Leave the sampler's denoise at 1.")
    FUNCTION = "make"
    DESCRIPTION = ("Experimental. You decide how the camera moves: choose a move for a picture, or for a finished clip. "
                   "Connect latent to the sampler and prompt to 'MAGI-2 Home Text Encode'.")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "picture": ("IMAGE,VIDEO", {"tooltip": "The first moment of the clip. Or a finished clip from 'Load Video', which then gets another camera."}),
            "move": (list(C.MOVES), {"default": "push in", "tooltip": "push, pull, slide, crane: the camera travels. pan, tilt: it turns on the spot. orbit: it circles around what stands in the middle."}),
            "distance": ("FLOAT", {"default": 1.0, "min": 0.1, "max": 3.0, "step": 0.1, "round": 0.01, "tooltip": "How far. For pan and orbit, 1 is a turn of 20 degrees, for tilt 14. For handheld: how much it shakes."}),
            "seconds": ("FLOAT", {"default": 5.0, "min": 0.1, "max": 3600.0, "step": 0.1, "tooltip": "The length of the clip. A finished clip that is longer ends there."}),
            "easing": (list(C.EASINGS), {"default": "soft start and end", "tooltip": "steady: the same speed from the first to the last frame."}),
            "prompt": ("STRING", {"multiline": True, "default": "", "dynamicPrompts": True, "placeholder": "What happens in the clip. The camera is added.", "tooltip": "Your prompt. The words for the camera are put in, before the sounds."}),
        }, "optional": {
            "depth": ("IMAGE,MASK", {"tooltip": "A depth picture from any depth node: near things then move more than far ones, as they really stand. Without it, the depth is guessed."}),
            "move_seconds": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 3600.0, "step": 0.1, "advanced": True, "tooltip": "How long the move takes. Shorter is faster, and the camera then stays still. 0: until the end of the clip."}),
            "wait_seconds": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 3600.0, "step": 0.1, "advanced": True, "tooltip": "For how long the camera stays still before it moves."}),
            "handheld": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 3.0, "step": 0.1, "round": 0.01, "advanced": True, "tooltip": "Adds the small movements of a hand to any move. 0: none."}),
            "handheld_seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "advanced": True, "tooltip": "Another number gives other small movements."}),
            "picture_is": ([C.START, C.END], {"default": C.START, "advanced": True, "tooltip": "When the clip shows your picture as it is. at the end: the camera arrives at it."}),
            "parallax": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.1, "round": 0.01, "advanced": True, "tooltip": "How much more near things move than far ones. 0: all alike, as if the picture were flat."}),
            "depth_colors": ([WHITE, BLACK], {"default": WHITE, "advanced": True, "tooltip": "white is near: bright parts of the depth picture are close to the camera. black is near: the other way round."}),
            "camera_words": ("BOOLEAN", {"default": True, "advanced": True, "tooltip": "Puts the words for the camera into the prompt. Off: the prompt stays as you wrote it."}),
            "width": ("INT", {"default": 0, "min": 0, "max": 16384, "step": 16, "advanced": True, "tooltip": "The size of the clip. What does not fit its shape is cut off. 0: the shape of your picture, with at most as many pixels as 896 x 512. A finished clip keeps its size."}),
            "height": ("INT", {"default": 0, "min": 0, "max": 16384, "step": 16, "advanced": True, "tooltip": "0: from the width, or the shape of the picture."}),
            "fps": ("FLOAT", {"default": 12.5, "min": 0.01, "max": 1000.0, "step": 0.5, "round": 0.001, "advanced": True, "tooltip": "Frames per second of the clip."}),
            "vae": ("VAE", {"tooltip": "The Wan 2.2 VAE: wan2.2_vae.safetensors. The output latent needs it."}),
            "strength": ("FLOAT", {"default": 0.85, "min": 0.01, "max": 1.0, "step": 0.01, "round": 0.001, "advanced": True, "tooltip": "How much is made new. 0.8: follows the camera more exactly. 0.9: more life, less camera. For a finished clip: 0.75."}),
            "sound": ([KEEP, NEW], {"default": KEEP, "advanced": True, "tooltip": "For a finished clip. keep: its own sound, unchanged. new: made from the prompt, as for a picture."}),
        }, "hidden": {"node_id": "UNIQUE_ID"}}

    def make(self, picture, move, distance, seconds, easing, prompt="", depth=None, move_seconds=0., wait_seconds=0., handheld=0., handheld_seed=0, picture_is=C.START, parallax=1.,
             depth_colors=WHITE, camera_words=True, width=0, height=0, fps=12.5, vae=None, strength=.85, sound=KEEP, node_id=None):
        import torch
        from comfy import model_management as mm
        from comfy_api.latest import InputImpl, Types
        from .engine.inputs import fitted
        clip, heard, n = not isinstance(picture, torch.Tensor), [], max(1, round(seconds * fps))
        if clip:
            first, heard = taken(picture, fps, seconds, vae is not None, width, height)
            n, H, W = first.shape[:3]
            w, h = picture.get_dimensions() if hasattr(picture, "get_dimensions") else (W, H)
        else:
            if not len(picture):
                raise SetupError("No picture arrived. Connect one to `picture`.")
            h, w = picture.shape[1:3]
            W, H = C.size_for(w, h, width, height, C.most_for(False, vae is not None, width, height))
            first = fitted(picture[:1, ..., :3].float().cpu(), W, H, "crop")[0].clamp(0, 1).numpy()
        near = None
        if depth is not None:
            near = []
            for d in depth if clip else depth[:1]:                   # pictures, or masks: for a clip one for each of its frames, or one for all
                d = d.float().cpu()
                d = (d[..., :3].mean(-1) if d.ndim == 3 else d)[None, ..., None].expand(-1, -1, -1, 3)
                if d.shape[1:3] != (h, w):                           # a depth node may give another size, but of the same picture
                    d = fitted(d, w, h, "stretch")
                near.append(C.nearness(fitted(d, W, H, "crop")[0, ..., 0].numpy(), depth_colors == WHITE))
            near = near[0] if len(near) == 1 else np.stack([near[round(i * (len(near) - 1) / max(1, n - 1))] for i in range(n)])
        frames, known = np.empty((n, H, W, 3), np.float32), np.empty((n, H // 16, W // 16), np.float32)
        for i, (x, seen) in enumerate(C.film(first, move, n, fps, distance, easing, wait_seconds, move_seconds, handheld, handheld_seed, picture_is, near, parallax, lambda i: mm.throw_exception_if_processing_interrupted())):
            frames[i], known[i] = x, seen.reshape(H // 16, 16, W // 16, 16).mean((1, 3))
        seconds = n / fps if clip else seconds
        long = move_seconds or max(.1, seconds - wait_seconds)
        words = C.words(move, distance, long, handheld, wait_seconds + long < seconds - .3)
        text = C.with_words(prompt, words, CAMERA_MOVES.values()) if camera_words else prompt
        log.info("Camera Move: %s, %d frames at %d x %d. %s", move, n, W, H, words)
        audio = {"waveform": heard[0][None], "sample_rate": heard[1]} if heard and heard[0].numel() else None
        video = InputImpl.VideoFromComponents(Types.VideoComponents(images=torch.from_numpy(frames), frame_rate=Fraction(fps).limit_denominator(1001), audio=audio))
        return {"ui": preview((frames * 255 + .5).clip(0, 255).astype(np.uint8), fps), "result": (video, text, self.begin(video, known, vae, strength, sound if clip else NEW, picture_is, f"Camera Move: {move}, {n / fps:.2f} s at {W} x {H}.", node_id))}

    @staticmethod
    def begin(video, known, vae, strength, sound, picture_is, line, node_id=None):
        """The LATENT that begins with the rough video, as 'Improve Clip' makes it. Its first moment stays as it is, or its last one. What was not in the picture begins from pure noise: else it would stay blurred."""
        if vae is None:
            from comfy_execution.graph_utils import ExecutionBlocker
            return ExecutionBlocker(NEEDS_VAE)                       # only a sampler that is connected to it says so
        import torch
        video.line = line
        latent, = MAGI2HomeImprove().make(video, vae, strength, sound=sound, node_id=node_id)
        mask = latent["noise_mask"].unbind()[0]
        mask[:, :, 0 if picture_is == C.START else -1] = 0
        new = M.unseen(torch.from_numpy(known), mask.shape[2]) & (mask[0, 0] > 0)
        if new.any():
            latent[M.KEY]["new"] = new
        return latent


NODE_CLASS_MAPPINGS = {"MAGI2HomeCameraMove": MAGI2HomeCameraMove}
NODE_DISPLAY_NAME_MAPPINGS = {"MAGI2HomeCameraMove": "MAGI-2 Home Camera Move"}
