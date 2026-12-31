"""'MAGI-2 Home Change Seconds': a few seconds of a finished clip once more, with other words. What it does is in engine/seconds.py."""
from .engine import seconds as S
from .nodes import _say


class MAGI2HomeChangeSeconds:
    CATEGORY = "MAGI-2 Home/Edit"
    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("latent",)
    OUTPUT_TOOLTIPS = ("For latent_image of the sampler. 'MAGI-2 Home Decode' then gives the whole clip with the new part in it.",)
    FUNCTION = "make"
    EXPERIMENTAL = True
    DESCRIPTION = "Makes a part of a finished clip again. Everything before and after it stays as it is. In the prompt, describe the clip as it shall be."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "video": ("VIDEO,IMAGE", {"tooltip": "The clip, from 'Load Video' or 'MAGI-2 Home Decode'."}),
            "vae": ("VAE", {"tooltip": "The Wan 2.2 VAE: wan2.2_vae.safetensors."}),
            "start": ("FLOAT", {"display_name": "from", "default": 2.0, "min": 0.0, "max": 36000.0, "step": 0.1, "round": 0.001, "tooltip": "The second at which the new part begins. You can also drag the handles below the clip."}),
            "end": ("FLOAT", {"display_name": "to (0: end)", "default": 3.5, "min": 0.0, "max": 36000.0, "step": 0.1, "round": 0.001, "tooltip": "The second at which it ends. 0: the end of the clip."}),
            "change": (list(S.WHAT), {"default": S.BOTH, "tooltip": "What is made again in this part. The other one stays."}),
            "seen_seconds": ("FLOAT", {"default": 3.0, "min": 0.0, "max": 3600.0, "step": 0.5, "advanced": True, "tooltip": "How much of the clip the model sees before and after the new part. More takes longer."}),
            "width": ("INT", {"default": 0, "min": 0, "max": 16384, "step": 16, "advanced": True, "tooltip": "The size at which the new part is made. 0: as the clip, at most 1280 x 720 in area. The finished clip keeps its own."}),
            "height": ("INT", {"default": 0, "min": 0, "max": 16384, "step": 16, "advanced": True, "tooltip": "0: as the clip."}),
            "model_fps": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1000.0, "step": 0.5, "round": 0.001, "advanced": True, "tooltip": "Frames per second that the model makes. 0: as the clip, at most 32. The nearest that divides the clip's own is taken, and the finished clip keeps its own."}),
            "batch_size": ("INT", {"default": 1, "min": 1, "max": 4096, "advanced": True, "tooltip": "Several versions to choose from."}),
            "match_colors": ("BOOLEAN", {"default": True, "advanced": True, "tooltip": "Give the new part the brightness, contrast and colors of the clip around it."}),
        }, "optional": {
            "audio": ("AUDIO", {"tooltip": "The sound of a clip that comes as frames. Beside a video, it replaces the video's own."}),
            "fps": ("FLOAT", {"default": 12.5, "min": 1.0, "max": 240.0, "step": 0.01, "advanced": True, "tooltip": "Only for a clip that comes as frames."}),
        }, "hidden": {"node_id": "UNIQUE_ID"}}

    def make(self, video, vae, start, end, change=S.BOTH, seen_seconds=3., width=0, height=0, model_fps=0., batch_size=1, match_colors=True, audio=None, fps=12.5, node_id=None):
        return (S.make(video, vae, start, end, change, seen_seconds, width, height, model_fps, batch_size, match_colors, audio, fps, _say(node_id)),)


NODE_CLASS_MAPPINGS = {"MAGI2HomeChangeSeconds": MAGI2HomeChangeSeconds}
NODE_DISPLAY_NAME_MAPPINGS = {"MAGI2HomeChangeSeconds": "MAGI-2 Home Change Seconds"}
