"""The optional node between 'MAGI-2 Home Load Model' and a sampler that lets steps take results of an earlier step."""


class MAGI2HomeShortcuts:
    CATEGORY = "MAGI-2 Home"
    RETURN_TYPES = ("MAGI2_HOME_MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "set"
    DESCRIPTION = ("Experimental. Speed before quality: some steps take results of an earlier step instead of computing them again. Fine details and small movements suffer. "
                   "The first steps, which decide what happens, are always computed.")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MAGI2_HOME_MODEL",),
            "shortcut": (["off", "balanced", "fast", "turbo"], {"tooltip": "What you give up for speed.\n"
                "off: nothing, every step is computed.\n"
                "balanced: every second step from step 5 on takes the experts' results of the step before and reads nothing from the SSD. 6 of 16 steps, 2 of 8. Needs the most RAM.\n"
                "fast: a step takes nearly everything from the step before, sound included, if the clip has hardly changed. At most every second step.\n"
                "turbo: like fast, but from step 4 on, up to two steps in a row, and with more change. The fastest, and furthest from the clip without this node."}),
            "first_step": ("INT", {"display_name": "first_step (0: auto)", "default": 0, "min": 0, "max": 10000, "advanced": True, "tooltip": "The first step that may take a shortcut. Lower: faster, but actions can change. 0: step 5, with turbo step 4."}),
            "last_step": ("INT", {"display_name": "last_step (0: auto)", "default": 0, "min": 0, "max": 10000, "advanced": True, "tooltip": "The last step that may take a shortcut. Lower: cleaner details, slower. 0: with balanced all but the last step, with fast all but the last 3, with turbo all but the last 2."}),
            "in_a_row": ("INT", {"display_name": "in_a_row (0: auto)", "default": 0, "min": 0, "max": 10000, "advanced": True, "tooltip": "How many steps one after the other may take a shortcut before one is computed. More: faster, less exact. 0: 1, with turbo 2."}),
            "change": ("FLOAT", {"display_name": "change (0: auto)", "default": 0.0, "min": 0.0, "max": 10.0, "step": 0.005, "round": 0.001, "advanced": True, "tooltip": "For fast and turbo: how much the clip may have changed for a shortcut. Higher: more shortcuts, less exact. The log shows it for every step. 0: 0.065 with fast, 0.08 with turbo."}),
        }}

    def set(self, model, shortcut, first_step=0, last_step=0, in_a_row=0, change=0.):
        from .engine import shortcuts
        return ({**model, "options": {**model.get("options", {}), "shortcuts": shortcuts.choose(shortcut, first_step, last_step, in_a_row, change)}},)


NODE_CLASS_MAPPINGS = {"MAGI2HomeShortcuts": MAGI2HomeShortcuts}
NODE_DISPLAY_NAME_MAPPINGS = {"MAGI2HomeShortcuts": "MAGI-2 Home Shortcuts"}
