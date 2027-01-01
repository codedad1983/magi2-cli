"""'MAGI-2 Home Variation': more clips like the one you like. It gives a sampler the noise of that clip with a little of another noise."""


class MAGI2HomeVariation:
    CATEGORY = "MAGI-2 Home/Edit"
    RETURN_TYPES = ("NOISE",)
    RETURN_NAMES = ("noise",)
    OUTPUT_TOOLTIPS = ("For noise of 'MAGI-2 Home Sampler (Advanced)' or ComfyUI's 'SamplerCustomAdvanced'. Replaces their seed.",)
    FUNCTION = "make"
    DESCRIPTION = "Makes variations of a clip you like. Enter its seed and leave prompt, size, length and steps as they were. Connect noise of 'MAGI-2 Home Sampler (Advanced)'."

    @classmethod
    def INPUT_TYPES(cls):
        most = 0xffffffffffffffff
        return {"required": {                                        # not "seed": ComfyUI would add "control after generate" to it, and this one stays
            "clip_seed": ("INT", {"default": 42, "min": 0, "max": most, "tooltip": "The seed of the clip you like."}),
            "variation": ("FLOAT", {"default": 0.2, "min": 0.0, "max": 1.0, "step": 0.05, "round": 0.001, "tooltip": "How different the new clip is. 0: the same clip. 1: another clip."}),
            "variation_seed": ("INT", {"default": 1, "min": 0, "max": most, "control_after_generate": True, "tooltip": "Each number gives another variation. With batch_size 4, one run makes four: this number and the next three."}),
        }, "optional": {
            "sound_variation": ("FLOAT", {"default": -1.0, "min": -1.0, "max": 1.0, "step": 0.05, "round": 0.001, "advanced": True, "tooltip": "The same for the sound. -1: as variation. 0: the sound begins from the same noise. Picture and sound are made together, so each still follows the other."}),
        }}

    def make(self, clip_seed, variation, variation_seed, sound_variation=-1.):
        from .engine.variation import Variation
        return (Variation(clip_seed, variation, variation_seed, None if sound_variation < 0 else sound_variation),)


NODE_CLASS_MAPPINGS = {"MAGI2HomeVariation": MAGI2HomeVariation}
NODE_DISPLAY_NAME_MAPPINGS = {"MAGI2HomeVariation": "MAGI-2 Home Variation"}
