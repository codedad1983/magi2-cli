"""'MAGI-2 Home Camera Move': one picture and a move become a rough video, whose camera the clip follows."""
import logging
import os
import uuid
from fractions import Fraction

import numpy as np

from .engine import camera as C
from .engine.settings import SetupError
from .prompt_node import CAMERA_MOVES

log = logging.getLogger("MAGI-2 Home")
WHITE, BLACK = "white is near", "black is near"
SEEN = 320                                                           # pixels of the preview's longer side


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


class MAGI2HomeCameraMove:
    CATEGORY = "MAGI-2 Home"
    EXPERIMENTAL = True
    OUTPUT_NODE = True                                               # so that the move can be seen without the clip
    RETURN_TYPES = ("VIDEO", "STRING")
    RETURN_NAMES = ("rough_video", "prompt")
    OUTPUT_TOOLTIPS = ("For ref_1 of 'MAGI-2 Home References', with take on 'camera and cuts'.", "Your prompt with the camera in it, for 'MAGI-2 Home Text Encode'.")
    FUNCTION = "make"
    DESCRIPTION = ("Experimental. You decide how the camera moves: a picture and a move become a rough video, and the clip follows its camera. "
                   "Connect rough_video to ref_1 of 'MAGI-2 Home References' and prompt to 'MAGI-2 Home Text Encode'.")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "picture": ("IMAGE", {"tooltip": "The first moment of the clip. Connect the same picture to first_frame of 'MAGI-2 Home Empty Latent'."}),
            "move": (list(C.MOVES), {"default": "push in", "tooltip": "push, pull, slide, crane: the camera travels. pan, tilt: it turns on the spot. orbit: it circles around what stands in the middle."}),
            "distance": ("FLOAT", {"default": 1.0, "min": 0.1, "max": 3.0, "step": 0.1, "round": 0.01, "tooltip": "How far. For pan and orbit, 1 is a turn of 20 degrees, for tilt 14. For handheld: how much it shakes."}),
            "seconds": ("FLOAT", {"default": 5.0, "min": 0.1, "max": 3600.0, "step": 0.1, "tooltip": "The length of your clip, the same as in 'MAGI-2 Home Empty Latent'. MAGI-2 was made for reference videos of 2 to 30 seconds."}),
            "easing": (list(C.EASINGS), {"default": "soft start and end", "tooltip": "steady: the same speed from the first to the last frame."}),
            "prompt": ("STRING", {"multiline": True, "default": "", "dynamicPrompts": True, "placeholder": "What happens in the clip. The camera is added.", "tooltip": "Your prompt. The words for the camera are put in, before the sounds."}),
        }, "optional": {
            "depth": ("IMAGE,MASK", {"tooltip": "A depth picture from any depth node: near things then move more than far ones, as they really stand. Without it, the depth is guessed."}),
            "move_seconds": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 3600.0, "step": 0.1, "advanced": True, "tooltip": "How long the move takes. Shorter is faster, and the camera then stays still. 0: until the end of the clip."}),
            "wait_seconds": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 3600.0, "step": 0.1, "advanced": True, "tooltip": "For how long the camera stays still before it moves."}),
            "handheld": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 3.0, "step": 0.1, "round": 0.01, "advanced": True, "tooltip": "Adds the small movements of a hand to any move. 0: none."}),
            "handheld_seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "advanced": True, "tooltip": "Another number gives other small movements."}),
            "picture_is": ([C.START, C.END], {"default": C.START, "advanced": True, "tooltip": "When the clip shows your picture. at the end: the camera arrives at it. Connect it to last_frame of 'MAGI-2 Home Empty Latent' then."}),
            "parallax": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.1, "round": 0.01, "advanced": True, "tooltip": "How much more near things move than far ones. 0: all alike, as if the picture were flat."}),
            "depth_colors": ([WHITE, BLACK], {"default": WHITE, "advanced": True, "tooltip": "white is near: bright parts of the depth picture are close to the camera. black is near: the other way round."}),
            "camera_words": ("BOOLEAN", {"default": True, "advanced": True, "tooltip": "Puts the words for the camera into the prompt. Off: the prompt stays as you wrote it."}),
            "width": ("INT", {"default": 0, "min": 0, "max": 16384, "step": 16, "advanced": True, "tooltip": "Only for a clip of another shape than your picture: its width and height. The edges are cut off, as frame_fit 'crop' does. 0: the shape of the picture."}),
            "height": ("INT", {"default": 0, "min": 0, "max": 16384, "step": 16, "advanced": True, "tooltip": "0: from the width, or the shape of the picture."}),
            "fps": ("FLOAT", {"default": 12.5, "min": 0.01, "max": 1000.0, "step": 0.5, "round": 0.001, "advanced": True, "tooltip": "Frames per second of the rough video. The model reads a reference video at 12.5."}),
        }}

    def make(self, picture, move, distance, seconds, easing, prompt="", depth=None, move_seconds=0., wait_seconds=0., handheld=0., handheld_seed=0, picture_is=C.START, parallax=1.,
             depth_colors=WHITE, camera_words=True, width=0, height=0, fps=12.5):
        import torch
        from comfy import model_management as mm
        from comfy_api.latest import InputImpl, Types
        from .engine.inputs import fitted
        if not len(picture):
            raise SetupError("No picture arrived. Connect one to `picture`.")
        h, w = picture.shape[1:3]
        W, H = C.size_for(w, h, width, height)
        first = fitted(picture[:1, ..., :3].float().cpu(), W, H, "crop")[0].clamp(0, 1).numpy()
        near = None
        if depth is not None:
            d = depth[0].float().cpu()                               # one picture, or a mask
            d = (d[..., :3].mean(-1) if d.ndim == 3 else d)[None, ..., None].expand(-1, -1, -1, 3)
            if d.shape[1:3] != (h, w):                               # a depth node may give another size, but of the same picture
                d = fitted(d, w, h, "stretch")
            near = C.nearness(fitted(d, W, H, "crop")[0, ..., 0].numpy(), depth_colors == WHITE)
        n = max(1, round(seconds * fps))
        frames = np.empty((n, H, W, 3), np.float32)
        for i, x in enumerate(C.film(first, move, n, fps, distance, easing, wait_seconds, move_seconds, handheld, handheld_seed, picture_is, near, parallax, lambda i: mm.throw_exception_if_processing_interrupted())):
            frames[i] = x
        long = move_seconds or max(.1, seconds - wait_seconds)
        words = C.words(move, distance, long, handheld, wait_seconds + long < seconds - .3)
        text = C.with_words(prompt, words, CAMERA_MOVES.values()) if camera_words else prompt
        log.info("Camera Move: %s, %d frames at %d x %d. %s", move, n, W, H, words)
        video = InputImpl.VideoFromComponents(Types.VideoComponents(images=torch.from_numpy(frames), frame_rate=Fraction(fps).limit_denominator(1001)))
        return {"ui": preview((frames * 255 + .5).clip(0, 255).astype(np.uint8), fps), "result": (video, text)}


NODE_CLASS_MAPPINGS = {"MAGI2HomeCameraMove": MAGI2HomeCameraMove}
NODE_DISPLAY_NAME_MAPPINGS = {"MAGI2HomeCameraMove": "MAGI-2 Home Camera Move"}
