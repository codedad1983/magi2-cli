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
    OUTPUT_TOOLTIPS = ("Stereo at 44.1 kHz. Connect to Create Video with the original images and fps, or to Preview Audio.", MAGI2HomeSampler.OUTPUT_TOOLTIPS[2])
    FUNCTION = "make"
    DESCRIPTION = "Makes new speech and noises for an existing video. The model sees a small copy of the pictures and ignores the old sound."

    @classmethod
    def INPUT_TYPES(cls):
        old = MAGI2HomeSampler.INPUT_TYPES()["required"]
        return {"required": {
            "model": old["model"],
            "positive": (old["text"][0], {"tooltip": "From MAGI-2 Home Text Encode. Describe what happens, the noises and the words spoken."}),
            "vae": ("VAE", {"tooltip": "wan2.2_vae.safetensors, for reading the pictures."}),
            "video": ("VIDEO,IMAGE", {"tooltip": "From Load Video or the images from Decode. For images connect fps too."}),
            "seed": old["seed"],
            "steps": ("INT", {"default": 16, "min": 1, "max": 10000, "tooltip": "Steps for the new sound. More steps take longer."}),
        }, "optional": {
            **REFS,
            "fps": ("FLOAT", {"default": 12.5, "min": 0.01, "max": 1000., "step": 0.01, "round": 0.001, "tooltip": "Original frames per second for an IMAGE batch. A VIDEO supplies its own rate."}),
            "longest_side": ("INT", {"default": 448, "min": 16, "max": 16384, "step": 16, "advanced": True, "tooltip": "Size in pixels of the pictures the model sees. Lower uses less memory."}),
            "model_fps": (["12.5", "25"], {"default": "12.5", "advanced": True, "tooltip": "Pictures per second shown to the model. 25 sees faster movements and takes longer."}),
            "quality": (old["quality"][0], {**old["quality"][1], "advanced": True}),
        }, "hidden": {"node_id": "UNIQUE_ID", "graph": "PROMPT"}}

    def __init__(self):
        self.home = MAGI2HomeSampler()

    def make(self, model, positive, vae, video, seed=42, steps=16, fps=12.5, longest_side=448, model_fps="12.5", quality="balanced", ref_latents=None, node_id=None, graph=None):
        try:
            references_wire(graph, node_id)
            return generate(self.home, model, positive, vae, video, seed, steps, fps, longest_side, model_fps, quality, ref_latents, node_id)
        finally:
            self.home.rest()


NODE_CLASS_MAPPINGS = {"MAGI2HomeNewSound": MAGI2HomeNewSound}
NODE_DISPLAY_NAME_MAPPINGS = {"MAGI2HomeNewSound": "MAGI-2 Home New Sound"}
