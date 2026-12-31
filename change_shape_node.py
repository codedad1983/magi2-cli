"""'MAGI-2 Home Change Shape': a finished clip from 16:9 to 9:16, square or wider. MAGI-2 paints what is missing around it."""
from .engine import change_shape as C
from .improve_node import KEEP, NEW, MAGI2HomeImprove


class MAGI2HomeChangeShape:
    CATEGORY = "MAGI-2 Home/Edit"
    EXPERIMENTAL = True
    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("latent",)
    OUTPUT_TOOLTIPS = ("For latent_image of 'MAGI-2 Home Sampler'. Leave its denoise at 1: the strength travels along.",)
    FUNCTION = "make"
    DESCRIPTION = "Experimental. Gives a finished clip another shape, such as 9:16 for phones: MAGI-2 paints what is missing around it. In the prompt, describe the whole picture, also what is outside the clip."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "video": ("VIDEO,IMAGE", {"tooltip": "The clip, from 'Load Video' or 'MAGI-2 Home Decode'."}),
            "vae": ("VAE", {"tooltip": "The Wan 2.2 VAE: wan2.2_vae.safetensors."}),
            "shape": (C.SHAPES, {"default": "9:16", "tooltip": "Width to height of the new clip. 9:16: tall, for phones. 21:9: wide, as in the cinema."}),
            "size": (C.SIZE, {"default": C.SAME, "tooltip": "as the clip: as many pixels as now, so the clip gets smaller in the picture. the clip keeps its size: the picture grows around it, which takes longer."}),
            "zoom": ("FLOAT", {"default": 1.0, "min": 1.0, "max": 100.0, "step": 0.05, "round": 0.001, "tooltip": "1: the whole clip can be seen. Higher: it is larger, its sides are cut off, and less is painted."}),
            "place": (C.PLACES, {"default": C.MIDDLE, "tooltip": "Where the clip lies in the new picture."}),
        }, "optional": {
            "follow": ("MASK", {"tooltip": "With a zoom above 1: what stays in the picture where the sides are cut off. One mask for the whole clip, or one for each frame."}),
            "strength": ("FLOAT", {"default": 0.9, "min": 0.01, "max": 1.0, "step": 0.05, "round": 0.001, "advanced": True, "tooltip": "How freely the new part is painted. Lower: closer to the clip's blurred edges, from which it begins. 1: from the prompt and the clip alone."}),
            "sound": ([KEEP, NEW], {"default": KEEP, "advanced": True, "tooltip": "keep: the clip's own sound, unchanged; a silent clip stays silent. new: made from the prompt, to fit the picture."}),
            "soft_edge": ("INT", {"default": 32, "min": 0, "max": 1024, "step": 2, "advanced": True, "tooltip": "Pixels inside the clip's edge in which old and new blend."}),
            "move_x": ("INT", {"default": 0, "min": -16384, "max": 16384, "advanced": True, "tooltip": "Pixels by which the clip moves from its place. Above 0: to the right."}),
            "move_y": ("INT", {"default": 0, "min": -16384, "max": 16384, "advanced": True, "tooltip": "Pixels by which the clip moves from its place. Above 0: down."}),
            "width": ("INT", {"default": 0, "min": 0, "max": 16384, "step": 16, "advanced": True, "tooltip": "Your own size instead of size. 0: from the height and shape, or as size says. With width and height, shape has no effect."}),
            "height": ("INT", {"default": 0, "min": 0, "max": 16384, "step": 16, "advanced": True, "tooltip": "0: from the width and shape, or as size says."}),
            "batch_size": ("INT", {"default": 1, "min": 1, "max": 4096, "advanced": True, "tooltip": "Several versions to choose from."}),
            "audio": ("AUDIO", {"tooltip": "The sound of a clip that comes as frames. Beside a video, it replaces the video's own."}),
            "fps": ("FLOAT", {"default": 12.5, "min": 0.01, "max": 1000.0, "step": 0.01, "advanced": True, "tooltip": "Only for a clip that comes as frames."}),
        }, "hidden": {"node_id": "UNIQUE_ID"}}

    def make(self, video, vae, shape, size=C.SAME, zoom=1., place=C.MIDDLE, follow=None, strength=.9, sound=KEEP, soft_edge=32, move_x=0, move_y=0, width=0, height=0, batch_size=1, audio=None, fps=12.5, node_id=None):
        canvas = C.Canvas(video, fps, shape, size, zoom, place, (move_x, move_y), follow, width, height)
        if follow is not None:
            if not canvas.cut:
                canvas.line += " follow has no effect, because nothing of the clip is cut off. Raise zoom."
            elif not bool((follow > 0).any()):
                canvas.line += " The mask in follow is empty, so the middle stays in the picture."
        return MAGI2HomeImprove().make(canvas, vae, strength, sound=sound, area=canvas.missing(), soft_edge=soft_edge, batch_size=batch_size, audio=audio, node_id=node_id)


NODE_CLASS_MAPPINGS = {"MAGI2HomeChangeShape": MAGI2HomeChangeShape}
NODE_DISPLAY_NAME_MAPPINGS = {"MAGI2HomeChangeShape": "MAGI-2 Home Change Shape"}
