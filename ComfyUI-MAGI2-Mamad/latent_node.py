"""'Save Latent': the finished clip as a file, before decoding."""
import logging
import os

from .engine import latent_file, rescue

OURS, THEIRS = "our nodes", "MAGI-2-ComfyUI"


class MAGI2HomeSaveLatent:
    CATEGORY = "MAGI-2 Home/Tools"
    RETURN_TYPES = ()
    FUNCTION, OUTPUT_NODE, INPUT_IS_LIST = "save", True, True
    DESCRIPTION = f"Saves video and sound as they come from the sampler, in output/{rescue.FOLDER}. '{rescue.NODE}' opens them again: to decode them later or in another way, or to go on from them."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "samples": ("MAGI2_SAMPLES,LATENT", {"tooltip": "Video and sound from the sampler. Either of its outputs fits. All clips of a batch go into one file."}),
            "filename_prefix": ("STRING", {"default": "MAGI-2", "tooltip": "The file's name. A number is added. With a / it goes into a folder of its own: fox/take."}),
            "keep_workflow": ("BOOLEAN", {"default": True, "advanced": True, "tooltip": "The file holds the workflow with your prompt: drop it on the page to open it. Turn off before sharing private settings."}),
        }, "optional": {
            "format": ([OURS, THEIRS], {"default": OURS, "advanced": True, "tooltip": f"{OURS}: with everything that our samplers know about the clip, for '{rescue.NODE}'. {THEIRS}: for its node Load Saved Clip, in output/{rescue.THEIRS}, without the workflow."}),
        }, "hidden": {"graph": "PROMPT", "extra": "EXTRA_PNGINFO"}}

    def save(self, samples, filename_prefix, keep_workflow=(True,), graph=None, extra=None, format=(OURS,)):
        import folder_paths
        found, more = [], latent_file.workflow((graph or [None])[0], (extra or [None])[0]) if keep_workflow[0] else {}
        prefix = filename_prefix[0].replace("\\", "/").removeprefix(rescue.FOLDER + "/").strip("/") or "MAGI-2"
        for latent in latent_file.latents(samples):
            if format[0] == THEIRS and latent_file.fits(latent):      # a latent without sound is nothing for them
                from .nodes import _samples
                path = rescue.save_theirs(_samples(latent), prefix)
                found.append({"filename": os.path.basename(path), "subfolder": rescue.THEIRS, "type": "output"})
                logging.getLogger("MAGI-2 Home").info("Saved for MAGI-2-ComfyUI: %s", path)
                continue
            folder, name, count, sub, _ = folder_paths.get_save_image_path(f"{rescue.FOLDER}/{prefix}", folder_paths.get_output_directory())
            file = f"{name}_{count:05}_.latent"
            path = os.path.join(folder, file)
            latent_file.write(latent, path, more)
            found.append({"filename": file, "subfolder": sub, "type": "output"})
            logging.getLogger("MAGI-2 Home").info("Saved: %s, %.1f MB", path, os.path.getsize(path) / 1e6)
        return {"ui": {"latents": found}}


try:
    import nodes
    latent_file.teach(nodes)
except Exception as e:                                               # another ComfyUI than expected: ours work without it
    logging.getLogger("MAGI-2 Home").info("ComfyUI's own 'Save Latent' stays as it is: %s", e)

NODE_CLASS_MAPPINGS = {"MAGI2HomeSaveLatent": MAGI2HomeSaveLatent}
NODE_DISPLAY_NAME_MAPPINGS = {"MAGI2HomeSaveLatent": "MAGI-2 Home Save Latent"}
