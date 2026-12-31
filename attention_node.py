"""The optional node between 'MAGI-2 Home Load Model' and a sampler that lets attention leave pairs of tokens out."""


class MAGI2HomeAttention:
    CATEGORY = "MAGI-2 Home"
    RETURN_TYPES = ("MAGI2_HOME_MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "set"
    DESCRIPTION = ("Experimental. Makes long or large clips faster: the model compares every part of the clip with every other, and this node leaves out the comparisons that matter least. "
                   "Changes the picture a little, and can change actions. No faster if the PC waits for the SSD in every step.")

    @classmethod
    def INPUT_TYPES(cls):
        from .engine.layout import LAYERS, lora_start
        return {"required": {
            "model": ("MAGI2_HOME_MODEL",),
            "method": (["full", "mamad 0.7", "mamad", "sol", "spark", "spark adaptive", "flash (exact)", "sageattention 2 (8-bit)", "sageattention 3 (4-bit)", "kitchen (8-bit)"], {"tooltip": "Choose the method, the node sets the rest. The report shows what it used.\n"
                "full: nothing left out, as without this node.\n"
                "mamad 0.7: experimental, our newest Mamad-Attn, made for this model. RTX 50 for now; clips of more than 5 seconds or computed in pieces use 0.5 by themselves, other cards 0.6. Specks or dark spots: use full.\n"
                "mamad: version 0.5, for clips that must stay as they were.\n"
                "sol: keeps the comparisons that matter most.\n"
                "spark: keeps a fixed share of them, set with keep.\n"
                "spark adaptive: like spark, and the clip decides the share.\n"
                "The next four are experimental and leave nothing out, like full. If the package for one is missing, the report gives the command to install it.\n"
                "flash (exact): PyTorch's own, in 16 bits.\n"
                "sageattention 2 (8-bit), sageattention 3 (4-bit, RTX 50): from the package SageAttention.\n"
                "kitchen (8-bit): from ComfyUI's own package."}),
            "tau": ("FLOAT", {"display_name": "tau (0: auto)", "default": 0.0, "min": -10.0, "max": 10.0, "step": 0.05, "round": 0.01, "advanced": True, "tooltip": "How many comparisons are left out. Higher: faster, and further from the clip without this node. 0: automatic."}),
            "tau_noise": ("FLOAT", {"display_name": "tau_noise (-1: auto)", "default": -1.0, "min": -1.0, "max": 10.0, "step": 0.05, "round": 0.01, "advanced": True, "tooltip": "tau at the start of the clip; it rises to tau towards the end. Lower: the start stays closer to the clip without this node, and slower. 0: tau in all steps. -1: automatic."}),
            "keep": ("FLOAT", {"display_name": "keep (0: auto)", "default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01, "advanced": True, "tooltip": "The share of the comparisons that is kept: 0.3 is 30%. Lower: faster, and further from the clip without this node. 0: automatic."}),
            "extra_tokens": (["auto", 256, 192, 128, 64, 0], {"advanced": True, "tooltip": "Single tokens that are kept in addition. More: closer to the clip without this node, a little slower."}),
            "first_step": ("INT", {"display_name": "first_step (0: auto)", "default": 0, "min": 0, "max": 10000, "advanced": True, "tooltip": "The method starts at this step; the steps before leave nothing out. Lower: faster, but actions can change. 0: automatic." + lora_start()}),
            "last_step": ("INT", {"display_name": "last_step (10000: end)", "default": 10000, "min": 1, "max": 10000, "advanced": True, "tooltip": "The last step with the method; the steps after leave nothing out. Lower: closer to the clip without this node, slower. 10000: to the end."}),
            "full_layers": ("STRING", {"default": "auto", "advanced": True, "tooltip": f"Layers, 0 to {LAYERS - 1}, that never leave anything out, such as 0-3,36-39. More: closer to the clip without this node, slower. Empty: none."}),
        }, "optional": {                                             # added later: workflows and API files without it stay as they are
            "nearby_seconds": ("FLOAT", {"display_name": "nearby_seconds (0: off, -1: auto)", "default": 0.0, "min": -1.0, "max": 60.0, "step": 0.5, "round": 0.1, "tooltip": "Experimental, for clips longer than 30 s. In the second half of the steps, each moment of the picture sees only so many seconds before and after it. "
                "Sound, prompt and references are always seen in full. Lower: faster. -1: 4 s in clips longer than 30 s, off in shorter ones."}),
        }}

    def set(self, model, method, tau, tau_noise, keep, extra_tokens, first_step, last_step, full_layers, nearby_seconds=0.):
        from dataclasses import replace
        from comfy import model_management as mm
        from .engine import nearby, sparse
        from .engine.settings import SetupError
        near = nearby.choose(nearby_seconds)
        if near or model.get("options", {}).get("nearby"):           # this node decides, also over one before it
            model = {**model, "options": {**model.get("options", {}), "nearby": near}}
        if method == "full":
            return ({**model, "options": {**model.get("options", {}), "attention": None}},)
        try:
            choice = sparse.choose(method, tau, tau_noise, keep, extra_tokens, first_step, last_step, full_layers)
        except ValueError as e:
            raise SetupError(str(e)) from None
        missing = None if choice.method == "mamad" else sparse.ready(mm.get_torch_device(), choice.method)
        if missing:                                                  # said by the sampler: ComfyUI does not run this node again for the next seed
            return ({**model, "options": {**model.get("options", {}), "attention": replace(choice, missing=missing)}},)
        import torch
        if torch.cuda.is_available() and torch.cuda.get_device_capability(mm.get_torch_device())[0] != 12:
            import logging
            logging.getLogger("MAGI-2 Home").warning("Attention, %s: not tested yet on this card.", method)
        return ({**model, "options": {**model.get("options", {}), "attention": choice}},)


NODE_CLASS_MAPPINGS = {"MAGI2HomeAttention": MAGI2HomeAttention}
NODE_DISPLAY_NAME_MAPPINGS = {"MAGI2HomeAttention": "MAGI-2 Home Attention"}
