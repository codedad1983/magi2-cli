"""An output node for the three wires from Decode."""
from .engine import save as movie, shown


class MAGI2HomeSaveClip:
    CATEGORY = "MAGI-2 Home/Edit"
    RETURN_TYPES = ()
    FUNCTION, OUTPUT_NODE = "save", True
    DESCRIPTION = "Connect images, audio and fps from Decode. Saves a numbered movie in ComfyUI's output folder. Needs FFmpeg."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE", {"tooltip": "All frames from Decode, in order."}),
            "fps": ("FLOAT", {"forceInput": True, "tooltip": "Connect fps from Decode to keep the picture and sound together."}),
            "codec": (movie.CODECS, {"tooltip": "H.264 for sharing, H.265 for smaller files or ProRes for editing."}),
            "quality": (list(movie.QUALITY), {"default": "high", "tooltip": "Higher keeps more detail and makes a larger file."}),
            "fits_discord": ("BOOLEAN", {"default": False, "tooltip": "Find the best H.264 quality under 10 MB. Overrides codec, quality, bit depth and sound. May encode several times."}),
            "filename_prefix": ("STRING", {"default": "MAGI-2", "advanced": True, "tooltip": "A name without a folder or extension. A number is added automatically."}),
            "ten_bit": ("BOOLEAN", {"default": False, "advanced": True, "tooltip": "Finer gradients. Needs a compatible encoder and player. ProRes always uses 10 bits."}),
            "sound": (["AAC", "lossless"], {"advanced": True, "tooltip": "AAC for sharing, lossless ALAC for editing."}),
            "keep_workflow": ("BOOLEAN", {"default": True, "advanced": True, "tooltip": "Embed the workflow and prompt when available. The file then also tells your card, RAM, SSD speed and the time of each step. Turn off before sharing private settings."}),
        }, "optional": {
            "audio": ("AUDIO", {"tooltip": "Sound from Decode. Leave unconnected for a silent movie."}),
            "show_settings": (shown.CHOICES, {"default": shown.OFF, "tooltip": "A line below the picture: size, seconds, steps, LoRA strength, attention, card and the time from Run to the finished clip. The picture stays as it is."}),
        }, "hidden": {"graph": "PROMPT", "extra": "EXTRA_PNGINFO", "me": "UNIQUE_ID"}}

    @classmethod
    def VALIDATE_INPUTS(cls):
        try:
            movie.ffmpeg()
        except RuntimeError as error:
            return str(error)
        return True

    def save(self, images, fps, codec, quality, fits_discord, filename_prefix, ten_bit, sound,
             keep_workflow, audio=None, show_settings=shown.OFF, graph=None, extra=None, me=None):
        import folder_paths
        from comfy.cli_args import args
        from comfy.model_management import throw_exception_if_processing_interrupted
        metadata, about = {}, None
        try:
            height, width = images.shape[1:3]
            wire = ((graph or {}).get(str(me)) or {}).get("inputs", {}).get("images")
            parts, about = shown.about(graph, wire, width, height, len(images) / fps, show_settings == shown.SEED)
            if show_settings != shown.OFF:
                images = shown.Below(images, shown.strip(parts, width))
        except Exception as e:                                       # the clip is worth more than its line
            shown.log.warning("Save Clip: the settings can't be shown: %r", e)
        if keep_workflow and not args.disable_metadata:
            if graph is not None:
                metadata["prompt"] = graph
            if extra and "workflow" in extra:
                metadata["workflow"] = extra["workflow"]
            if about:
                metadata["magi2"] = about                            # for 'Copy for Discord' from the file
        path, details = movie.save(folder_paths.get_output_directory(), images, fps, audio=audio, codec=codec,
                                   quality=quality, fits_discord=fits_discord, filename_prefix=filename_prefix,
                                   ten_bit=ten_bit, sound=sound, metadata=metadata,
                                   interrupt=throw_exception_if_processing_interrupted)
        return {"ui": {"images": [{"filename": path.name, "subfolder": "", "type": "output"}],
                       "animated": [True], "magi2_saved": [details], "magi2_about": [about or {}]}}


NODE_CLASS_MAPPINGS = {"MAGI2HomeSaveClip": MAGI2HomeSaveClip}
NODE_DISPLAY_NAME_MAPPINGS = {"MAGI2HomeSaveClip": "MAGI-2 Home Save Clip"}
