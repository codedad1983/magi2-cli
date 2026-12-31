"""The node 'MAGI-2 Home Choose Picture': shows all pictures with their numbers and passes on the one you choose. Until then, the nodes behind it wait. web/choose.js draws them."""
import logging
import os
import uuid

log = logging.getLogger("MAGI-2 Home")


class MAGI2HomeChoosePicture:
    CATEGORY = "MAGI-2 Home/Tools"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("The chosen picture, for 'first_frame' of 'MAGI-2 Home Empty Latent' or 'ref_1' of 'MAGI-2 Home References'.",)
    INPUT_IS_LIST = True                                             # 'Decode' gives one entry for each picture
    FUNCTION, OUTPUT_NODE = "choose", True
    DESCRIPTION = "Shows several pictures and passes on the one you click. The nodes behind it wait until then: click a picture, then press Run again."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE", {"tooltip": "All pictures to choose from, from 'MAGI-2 Home Decode' or any other node."}),
            "number": ("INT", {"display_name": "number (0: wait)", "default": 0, "min": 0, "max": 100000, "tooltip": "The picture that goes on. Click a picture to set it. 0: the nodes behind this one wait until you choose."}),
        }, "hidden": {"node_id": "UNIQUE_ID"}}

    def choose(self, images, number, node_id=None):
        from comfy_execution.graph import ExecutionBlocker
        from .engine.settings import changed
        from .nodes import _say
        number, many = int(number[0]), [one[i:i + 1] for one in images for i in range(len(one))]
        if number > len(many):
            changed(f"number: {len(many)} instead of {number}, because there {'is only 1 picture' if len(many) == 1 else f'are only {len(many)} pictures'}.")
            number = len(many)
        say = _say((node_id or [None])[0])
        say(f"Picture {number} of {len(many)} goes on." if number else f"{len(many)} picture{'s' if len(many) > 1 else ''}. Click one, then press Run.")
        return {"ui": {"magi2_pictures": self._keep(many)}, "result": (many[number - 1] if number else ExecutionBlocker(None),)}

    def _keep(self, many):
        """The pictures for the page, in ComfyUI's temp folder. They are cleared at its next start."""
        import folder_paths
        from PIL import Image
        from .engine.scenes import bytes_of
        folder, run = folder_paths.get_temp_directory(), uuid.uuid4().hex[:12]
        os.makedirs(folder, exist_ok=True)
        out = []
        for i, one in enumerate(many, 1):
            name = f"magi2_choose_{run}_{i:03}.png"
            Image.fromarray(bytes_of(one[0])).save(os.path.join(folder, name), compress_level=1)
            out.append({"filename": name, "subfolder": "", "type": "temp"})
        return out


NODE_CLASS_MAPPINGS = {"MAGI2HomeChoosePicture": MAGI2HomeChoosePicture}
NODE_DISPLAY_NAME_MAPPINGS = {"MAGI2HomeChoosePicture": "MAGI-2 Home Choose Picture"}
