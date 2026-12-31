"""An output node for the three wires from Decode."""
from .engine import film, save as movie, save_also, shown


class MAGI2HomeSaveClip:
    CATEGORY = "MAGI-2 Home/Edit"
    RETURN_TYPES = ()
    FUNCTION, OUTPUT_NODE = "save", True
    DESCRIPTION = "Saves a clip in ComfyUI's output folder, with a number behind its name. Connect images, audio and fps of 'MAGI-2 Home Decode'. Needs FFmpeg."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE", {"tooltip": "From 'MAGI-2 Home Decode'."}),
            "fps": ("FLOAT", {"forceInput": True, "tooltip": "From 'MAGI-2 Home Decode', so that picture and sound stay together."}),
            "codec": (movie.CODECS, {"tooltip": "H.264: plays almost everywhere. H.265: smaller files. ProRes: for video editors."}),
            "quality": (list(movie.QUALITY), {"default": "high", "tooltip": "Higher: more detail, larger file."}),
            "fits_discord": ("BOOLEAN", {"default": False, "tooltip": "The best H.264 quality under 10 MB. Replaces codec, quality, ten_bit and sound. Takes a little longer."}),
            "filename_prefix": ("STRING", {"default": "MAGI-2", "advanced": True, "tooltip": "The file's name, without a folder. A number is added."}),
            "ten_bit": ("BOOLEAN", {"default": False, "advanced": True, "tooltip": "Finer gradients, if your player shows them. ProRes always has them."}),
            "sound": (["AAC", "lossless"], {"advanced": True, "tooltip": "AAC: for sharing. lossless: for editing, a larger file."}),
            "keep_workflow": ("BOOLEAN", {"default": True, "advanced": True, "tooltip": "The file holds the workflow with your prompt, and tells your card, RAM, SSD speed and the time of each step. Turn off before sharing private settings."}),
        }, "optional": {
            "audio": ("AUDIO", {"tooltip": "From 'MAGI-2 Home Decode'. Empty: a silent clip."}),
            "show_settings": (shown.CHOICES, {"default": shown.OFF, "tooltip": "A line below the picture: size, seconds, steps, LoRA strength, attention, card and the time from Run to the finished clip. The picture stays as it is."}),
            "also": (save_also.CHOICES, {"default": save_also.NOTHING, "advanced": True, "tooltip": "A further file beside the clip. GIF: at most 640 pixels wide. WebP: in all colors, at the clip's size. single pictures: a folder of PNG files, without subtitles and settings. sound alone: WAV. None of them holds the workflow."}),
            "subtitles": ("STRING", {"forceInput": True, "tooltip": "Drawn into the picture. The text of an SRT file, with its times. Or one subtitle in each line: they then share the length of the clip."}),
            film.SETTING: ("BOOLEAN", {"default": False, "advanced": True, "tooltip": "Experimental. The pictures go from the decoder straight into the file, so both happen at once and a long clip needs much less RAM. The pictures are the same. Works if images comes straight from Decode and goes nowhere else."}),
            "encoder": (["processor", "graphics card"], {"advanced": True, "tooltip": "graphics card: Experimental. Its own video encoder writes H.264 or H.265, and the file has another size. If it can't, the processor does it. ProRes and fits_discord always use the processor."}),
        }, "hidden": {"graph": "PROMPT", "extra": "EXTRA_PNGINFO", "me": "UNIQUE_ID"}}

    @classmethod
    def VALIDATE_INPUTS(cls):
        try:
            movie.ffmpeg()
        except RuntimeError as error:
            return str(error)
        return True

    def save(self, images, fps, codec, quality, fits_discord, filename_prefix, ten_bit, sound,
             keep_workflow, audio=None, show_settings=shown.OFF, also=save_also.NOTHING, subtitles=None, while_decoding=False, encoder="processor",
             graph=None, extra=None, me=None):
        import folder_paths
        from comfy.cli_args import args
        from comfy.model_management import throw_exception_if_processing_interrupted
        if film.waiting(images):
            if not while_decoding or also != save_also.NOTHING or subtitles and subtitles.strip():        # these need all pictures
                images = images.whole()
            elif fits_discord or show_settings != shown.OFF:         # more than one pass, or the time is wanted in the first picture
                images = film.kept(images, codec == "ProRes" or ten_bit and not fits_discord)
        at_once, size, line = film.waiting(images), images.shape, None
        private = not keep_workflow or args.disable_metadata

        def settings():
            """What goes into the file. The clip's time ends here."""
            nonlocal line
            metadata, about = {}, None
            try:
                wire = ((graph or {}).get(str(me)) or {}).get("inputs", {}).get("images")
                line, about = shown.about(graph, wire, size[2], size[1], size[0] / fps, show_settings == shown.SEED)
            except Exception as e:                                   # the clip is worth more than its line
                shown.log.warning("Save Clip: the settings can't be shown: %r", e)
            if not private:
                from .engine.media_files import shared
                its, more = shared(graph, extra)
                if its is not None:
                    metadata["prompt"] = its
                if more and "workflow" in more:
                    metadata["workflow"] = more["workflow"]
                if about:
                    metadata["magi2"] = about                        # for 'Copy for Discord' from the file
            told.update(about or {})
            return metadata
        told, plain, notes = {}, images, []
        metadata = settings if at_once else settings()
        if subtitles and subtitles.strip():
            try:
                images, note = save_also.subtitled(images, fps, subtitles)
                notes += note
            except Exception as e:                                   # the clip is worth more than its subtitles
                shown.log.warning("Save Clip: the subtitles can't be shown: %r", e)
        if line and show_settings != shown.OFF:
            try:
                images = shown.Below(images, shown.strip(line, size[2]))
            except Exception as e:
                shown.log.warning("Save Clip: the settings can't be shown: %r", e)
        path, details = movie.save(folder_paths.get_output_directory(), images, fps, audio=audio, codec=codec,
                                   quality=quality, fits_discord=fits_discord, filename_prefix=filename_prefix,
                                   ten_bit=ten_bit, sound=sound, metadata=metadata,
                                   interrupt=throw_exception_if_processing_interrupted, card=encoder == "graphics card")
        if also != save_also.NOTHING:
            try:
                notes.append("also " + save_also.save(also, path, plain if also == save_also.PICTURES else images, fps, audio, throw_exception_if_processing_interrupted))
            except (RuntimeError, OSError, ValueError, ImportError, KeyError) as e:       # the clip itself is there
                shown.log.warning("Save Clip: the clip is saved, %s is not: %s", also, e)
                notes.append(f"{also} could not be written, see the log")
        details = " · ".join([details, *notes])
        return {"ui": {"images": [{"filename": path.name, "subfolder": "", "type": "output"}],
                       "animated": [True], "magi2_saved": [details], "magi2_about": [told]}}


NODE_CLASS_MAPPINGS = {"MAGI2HomeSaveClip": MAGI2HomeSaveClip}
NODE_DISPLAY_NAME_MAPPINGS = {"MAGI2HomeSaveClip": "MAGI-2 Home Save Clip"}
