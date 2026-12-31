"""New Sound for a video or a batch of frames."""
from .engine.alisson import references_wire
from .engine.inputs import REFS
from .engine.new_sound import generate
from .nodes import MAGI2HomeSampler


class MAGI2HomeNewSound:
    CATEGORY = "MAGI-2 Home/Edit"
    RETURN_TYPES = ("AUDIO", "STRING")
    RETURN_NAMES = ("audio", "report")
    OUTPUT_IS_LIST = (True, False)
    OUTPUT_TOOLTIPS = ("The new sound. For 'Create Video', with the video's own images and fps, or 'Preview Audio'.", MAGI2HomeSampler.OUTPUT_TOOLTIPS[2])
    FUNCTION = "make"
    DESCRIPTION = "Makes new speech and noises for a finished video. The model sees a small copy of the pictures. With strength below 1 it begins from the old sound."

    @classmethod
    def INPUT_TYPES(cls):
        old = MAGI2HomeSampler.INPUT_TYPES()["required"]
        return {"required": {
            "model": old["model"],
            "positive": (old["text"][0], {"tooltip": "From 'MAGI-2 Home Text Encode'. Describe what happens, the noises and the words spoken."}),
            "vae": ("VAE", {"tooltip": "The Wan 2.2 VAE: wan2.2_vae.safetensors."}),
            "video": ("VIDEO,IMAGE", {"tooltip": "From 'Load Video', or images from 'MAGI-2 Home Decode'. With images, connect fps too."}),
            "seed": (old["seed"][0], {**old["seed"][1], "tooltip": "Another number gives another sound."}),
            "steps": ("INT", {"default": 16, "min": 1, "max": 10000, "tooltip": "More steps can sound cleaner and take longer."}),
        }, "optional": {
            **REFS,
            "fps": ("FLOAT", {"default": 12.5, "min": 0.01, "max": 1000., "step": 0.01, "round": 0.001, "tooltip": "Only for a video that comes as frames."}),
            "longest_side": ("INT", {"default": 448, "min": 16, "max": 16384, "step": 16, "advanced": True, "tooltip": "The longer side, in pixels, of the pictures that the model sees. Lower needs less memory."}),
            "model_fps": (["12.5", "25"], {"default": "12.5", "advanced": True, "tooltip": "Frames per second that the model sees. 25: for fast action, takes longer."}),
            "quality": (old["quality"][0], {**old["quality"][1], "advanced": True}),
            "strength": ("FLOAT", {"default": 1., "min": .05, "max": 1., "step": .05, "round": .001, "tooltip": "How much of the sound is made again. 1: everything, without the old sound. To keep the words and their timing, try 0.6."}),
            "old_sound": ("AUDIO,MAGI2_SAMPLES,LATENT", {"tooltip": "For strength below 1: the sound to begin from. 'samples' of the sampler, or an audio. Not needed if the video has its sound inside."}),
        }, "hidden": {"node_id": "UNIQUE_ID", "graph": "PROMPT"}}

    def __init__(self):
        self.home = MAGI2HomeSampler()

    def make(self, model, positive, vae, video, seed=42, steps=16, fps=12.5, longest_side=448, model_fps="12.5", quality="balanced", ref_latents=None, strength=1., old_sound=None, node_id=None, graph=None):
        try:
            references_wire(graph, node_id)
            return generate(self.home, model, positive, vae, video, seed, steps, fps, longest_side, model_fps, quality, ref_latents, node_id, strength, old_sound)
        finally:
            self.home.rest()


NODE_CLASS_MAPPINGS = {"MAGI2HomeNewSound": MAGI2HomeNewSound}
NODE_DISPLAY_NAME_MAPPINGS = {"MAGI2HomeNewSound": "MAGI-2 Home New Sound"}
