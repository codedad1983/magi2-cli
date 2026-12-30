"""The node 'MAGI-2 Home Idea': writes the prompt on this PC, from one sentence. web/idea.js shows it in the node, where it can be changed."""
import logging

AUTO, PROGRAM = "auto", "Ollama or LM Studio"
FIRST, REFERENCE, LOOK = "first picture", "ref_1", "only for the idea"                  # as in engine/idea.py, which is loaded only when it writes

log = logging.getLogger("MAGI-2 Home")


def _files():
    import folder_paths
    return folder_paths.get_filename_list("text_encoders")


def _ours(names):
    from .nodes import _texts
    return next((n for n in _texts() if n in names), None)


def _choose():
    import comfy.model_management as mm
    import folder_paths
    import os
    from .engine import idea as I
    names = [n for n in _files() if I.WRITERS.search(I.leaf(n)) and folder_paths.get_full_path("text_encoders", n)]
    sizes = {n: os.path.getsize(folder_paths.get_full_path("text_encoders", n)) for n in names}
    return I.choose(names, sizes, mm.get_total_memory(mm.get_torch_device()), _ours(names))


class MAGI2HomeIdea:
    CATEGORY = "MAGI-2 Home/Tools"
    EXPERIMENTAL = True
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("prompt",)
    OUTPUT_TOOLTIPS = ("The written prompt. Connect it to 'prompt' of 'MAGI-2 Home Text Encode'.",)
    OUTPUT_NODE = True                                               # so that it can run without the clip
    FUNCTION = "write"
    DESCRIPTION = "Writes a long, exact prompt from one sentence, on your PC. The file that reads the prompts writes it too, so nothing has to be downloaded. The prompt appears in the node, where you can change it."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "idea": ("STRING", {"multiline": True, "default": "", "dynamicPrompts": True, "placeholder": "Your idea in one sentence, in any language", "tooltip": "In any language. What you name is kept: people, words they say, camera, music, several scenes."}),
            "seconds": ("FLOAT", {"default": 5.0, "min": 0.1, "max": 3600.0, "step": 0.5, "tooltip": "The length of the clip, so that the actions and the words fit into it. The same as in 'MAGI-2 Home Empty Latent'."}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": False, "tooltip": "Another number gives another prompt for the same idea."}),
            "prompt": ("STRING", {"multiline": True, "default": "", "dynamicPrompts": False, "placeholder": "The written prompt appears here. You can change it.", "tooltip": "What you change here is used, until you change the idea or a setting. An empty box gets the written prompt back."}),
        }, "optional": {
            "picture": ("IMAGE", {"tooltip": "The writer looks at it."}),
            "picture_is": ([FIRST, REFERENCE, LOOK], {"default": FIRST, "tooltip": "first picture: the clip begins with it. ref_1: a reference, several pictures are ref_1, ref_2 … only for the idea: MAGI-2 doesn't get it, so the prompt describes it. Connect the picture to MAGI-2 as well, except for the last."}),
            "writer": ([AUTO, PROGRAM, *_files()], {"default": AUTO, "advanced": True, "tooltip": "auto: Qwen3.5-27B, which reads the prompts of MAGI-2 too, if the card has 24 GB or more. On a smaller card the largest Qwen3.5 or Gemma 4 in models/text_encoders that fits. "
                                                                                                   "Or a model in Ollama or LM Studio. The writer leaves the card before the clip starts."}),
            "temperature": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 2.0, "step": 0.05, "advanced": True, "tooltip": "Lower: closer to your sentence. Higher: more ideas of its own. 0: always the most likely word, the seed does nothing."}),
            "max_tokens": ("INT", {"default": 2048, "min": 64, "max": 32768, "advanced": True, "tooltip": "The longest prompt that it may write. 100 words are about 130 tokens."}),
            "address": ("STRING", {"default": "", "advanced": True, "tooltip": "For Ollama or LM Studio. Empty: this PC, with the usual port. Or another PC in your network: its address, a colon and the port, 11434 for Ollama and 1234 for LM Studio."}),
            "model_name": ("STRING", {"default": "", "advanced": True, "tooltip": "For Ollama or LM Studio, such as qwen3.5:9b. Empty: the model listed at the top there."}),
        }, "hidden": {"extra_pnginfo": "EXTRA_PNGINFO"}}

    @classmethod
    def VALIDATE_INPUTS(cls, writer=AUTO):
        return True if writer in (AUTO, PROGRAM) or writer in _files() else f"{writer} was not found in models/text_encoders. Choose another writer, or auto."

    def write(self, idea, seconds, seed, prompt="", picture=None, picture_is=FIRST, writer=AUTO, temperature=0.7, max_tokens=2048, address="", model_name="", extra_pnginfo=None):
        if prompt.strip():
            return {"ui": {}, "result": (prompt.strip(),)}
        from .engine import idea as I
        if not idea.strip() and picture is None:
            raise I.IdeaError("Write your idea into 'MAGI-2 Home Idea'.")
        pictures = [I.smaller(picture[i:i + 1]) for i in range(min(len(picture), 10))] if picture is not None else []
        other = [address.strip(), model_name.strip()] if writer == PROGRAM else []
        key = I.key(idea.strip(), seconds, seed, picture_is if pictures else "", writer, temperature, max_tokens, *other, pictures=pictures)
        text = I.kept.get(key) or I.in_workflow(extra_pnginfo, key)
        if text is None:
            text = I.finished(self._ask(I, I.request(idea, seconds, len(pictures), picture_is), pictures, seed, writer, temperature, max_tokens, address, model_name))
        I.kept[key] = text
        return {"ui": {"idea_prompt": [text], "idea_key": [key]}, "result": (text,)}

    def _ask(self, I, text, pictures, seed, writer, temperature, most, address, model_name):
        import comfy.model_management as mm
        import folder_paths
        import time
        start = time.time()
        if writer == PROGRAM:
            answer = I.ask(address, model_name, text, pictures, seed, temperature, most, mm.throw_exception_if_processing_interrupted)
        else:
            name = _choose() if writer == AUTO else writer
            if name is None:
                raise I.IdeaError("No file in models/text_encoders can write. Press Download in 'MAGI-2 Home Load Model': it fetches Qwen3.5-27B, which 'MAGI-2 Home Text Encode' needs too.")
            log.info("Idea: %s writes the prompt.", I.leaf(name))
            answer = I.write(folder_paths.get_full_path_or_raise("text_encoders", name), text, pictures, seed, temperature, most)
        log.info("Idea: written in %.0f s.", time.time() - start)
        return answer


NODE_CLASS_MAPPINGS = {"MAGI2HomeIdea": MAGI2HomeIdea}
NODE_DISPLAY_NAME_MAPPINGS = {"MAGI2HomeIdea": "MAGI-2 Home Idea"}
