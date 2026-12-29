"""The optional node between 'MAGI-2 Home Load Model' and a sampler that lets attention leave pairs of tokens out."""


class MAGI2HomeAttention:
    CATEGORY = "MAGI-2 Home"
    RETURN_TYPES = ("MAGI2_HOME_MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "set"
    DESCRIPTION = ("Experimental. Cheaper attention. Faster when the card, not the SSD, sets the pace: long or large clips, or experts in RAM. Changes the picture a little, and can change actions. Without this node, and with 'full', every token meets every other token. "
                   "Sound and text always do. The log shows for every step what was left out.")

    @classmethod
    def INPUT_TYPES(cls):
        from .engine.layout import LAYERS
        return {"required": {
            "model": ("MAGI2_HOME_MODEL",),
            "method": (["full", "mamad", "sol", "spark", "spark adaptive"], {"tooltip": "mamad: Mamad-Attn 0.3, made for this model. It chooses the exact pairs token by token; all others count as averages. Experimental, for one clip without references. RTX 30, 40 and 50: with our own kernels, slower than full up to 896x512 and 5 s, faster at 1280x720. Tested on an RTX 5090 only, also with the kernels for RTX 30 and 40. Older cards: in plain PyTorch, much slower than full. Few clips so far: if you see specks or dark spots, use full. tau, tau_noise, keep and extra_tokens do nothing there. sol: exact pairs where a block of 64 tokens scores high, set by tau. spark: tokens grouped by likeness, a fixed share set by keep. spark adaptive: grouped, set by tau."}),
            "tau": ("FLOAT", {"default": 0.9, "min": -10.0, "max": 10.0, "step": 0.05, "tooltip": "For sol and spark adaptive. Higher: fewer exact pairs, faster, further from full attention."}),
            "tau_noise": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 10.0, "step": 0.05, "tooltip": "tau at pure noise. It then rises to tau as the noise falls. 0: tau in all steps."}),
            "keep": ("FLOAT", {"default": 0.3, "min": 0.01, "max": 1.0, "step": 0.01, "tooltip": "For spark: share of the blocks that stay exact. Our test clips used 0.3."}),
            "extra_tokens": ([256, 192, 128, 64, 0], {"tooltip": "For sol: single tokens that stay exact beside the blocks."}),
            "first_step": ("INT", {"default": 0, "min": 0, "max": 10000, "tooltip": "Steps before this one use full attention. 0: auto, 1 for mamad; for sol and spark, which changed actions in the first steps, step 7 of 16 or the same point of a shorter run (3 of 6)."}),
            "last_step": ("INT", {"default": 10000, "min": 1, "max": 10000, "tooltip": "Steps after this one use full attention."}),
            "full_layers": ("STRING", {"default": "0, 1, 38, 39", "tooltip": f"Layers that always use full attention, from 0 to {LAYERS - 1}. Ranges work: 0-3, 36-39."}),
        }}

    def set(self, model, method, tau, tau_noise, keep, extra_tokens, first_step, last_step, full_layers):
        from comfy import model_management as mm
        from .engine import sparse
        from .engine.settings import SetupError
        if method == "full":
            return ({**model, "options": {**model.get("options", {}), "attention": None}},)
        try:
            choice = sparse.Choice(method, tau, tau_noise, keep, int(extra_tokens), first_step, last_step, sparse.layers(full_layers))
        except ValueError as e:
            raise SetupError(str(e)) from None
        missing = None if method == "mamad" else sparse.ready(mm.get_torch_device())
        if missing:
            raise SetupError(missing)
        import torch
        if torch.cuda.is_available() and torch.cuda.get_device_capability(mm.get_torch_device())[0] != 12:
            import logging
            logging.getLogger("MAGI-2 Home").warning("Attention, %s: tested on an RTX 5090 only, not on this card.", method)
        return ({**model, "options": {**model.get("options", {}), "attention": choice}},)


NODE_CLASS_MAPPINGS = {"MAGI2HomeAttention": MAGI2HomeAttention}
NODE_DISPLAY_NAME_MAPPINGS = {"MAGI2HomeAttention": "MAGI-2 Home Attention"}
