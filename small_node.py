"""The optional node between 'MAGI-2 Home Load Model' and a sampler that makes the first steps at a smaller size."""


PIXELS, LBH, FOLDER = "pixels", "wan2.2_latent_resizer_fp16.safetensors", "latent_upscale_models"


def _upscalers():
    import folder_paths
    try: found = folder_paths.get_filename_list(FOLDER)
    except KeyError: found = []                                      # an older ComfyUI without this folder
    return [PIXELS, *found, *([] if any(name.replace("\\", "/").split("/")[-1] == LBH for name in found) else [LBH])]


def _file(name):
    if name in (None, PIXELS):
        return None
    import os
    import folder_paths
    path = folder_paths.get_full_path(FOLDER, name)
    if path is None:
        raise FileNotFoundError(f"{name} was not found. Download it (102 MB) from https://huggingface.co/LBH-123-AI/Wan-latent-Resizer and put it in {os.path.join(folder_paths.models_dir, FOLDER)}, then refresh the page. Or set upscaler to pixels.")
    return path


class MAGI2HomeSmallSteps:
    CATEGORY = "MAGI-2 Home"
    RETURN_TYPES = ("MAGI2_HOME_MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "set"
    DESCRIPTION = "Experimental. Makes the first steps at a smaller size, which is faster. Then the clip is enlarged and finished at its own size. Connect a second one for another size in between."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MAGI2_HOME_MODEL",),
            "vae": ("VAE", {"tooltip": "The Wan 2.2 VAE. It enlarges the clip between the small and the large steps."}),
            "small_steps": ("INT", {"default": 4, "min": 0, "max": 10000, "tooltip": "How many steps are small, counted from the start of the clip. More is faster and a little softer. 0: none. 'Attention' counts all steps: with 6 here, first_step 7 there keeps full attention in the small ones."}),
            "scale": ("FLOAT", {"default": 0.75, "min": 0.05, "max": 1.0, "step": 0.05, "round": 0.001, "tooltip": "Width and height of the small steps, as a part of the clip's own. 0.5 damaged fine details in our test."}),
        }, "optional": {
            "upscaler": (_upscalers(), {"default": PIXELS, "tooltip": "How the clip grows. pixels: decoded, enlarged and encoded again, 6 s for 5 s of video at 1280 x 720. Or a small network in models/latent_upscale_models, which takes 0.1 s "
                                                                      "and is softer where things move: wan2.2_latent_resizer_fp16.safetensors, 102 MB, from huggingface.co/LBH-123-AI/Wan-latent-Resizer."}),
        }}

    def set(self, model, vae, small_steps, scale, upscaler=None):
        from .engine.small import Choice
        from .nodes import WRONG_VAE
        if small_steps and getattr(vae, "latent_channels", 48) != 48:
            raise ValueError(WRONG_VAE)
        return ({**model, "small": sorted([*(model.get("small") or ()), Choice(small_steps, scale, vae, network=_file(upscaler))], key=lambda one: one.steps)} if small_steps and scale < 1 else model,)


NODE_CLASS_MAPPINGS = {"MAGI2HomeSmallSteps": MAGI2HomeSmallSteps}
NODE_DISPLAY_NAME_MAPPINGS = {"MAGI2HomeSmallSteps": "MAGI-2 Home Small Steps"}
