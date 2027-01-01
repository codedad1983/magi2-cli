"""ComfyUI nodes that run the full MAGI-2 on one home PC."""
if __package__:                                     # ComfyUI imports a package; the tests import the engine directly
    import logging
    from .engine.versions import notice
    if _old := notice():
        logging.getLogger("MAGI-2 Home").warning("%s", _old)
    from . import attention_node, nodes, prompt_node, small_node
    from .engine import inputs
    from .engine.report import VERSION
    logging.getLogger("MAGI-2 Home").info("ComfyUI-MAGI2-Mamad %s", VERSION)
    NODE_CLASS_MAPPINGS = {**nodes.NODE_CLASS_MAPPINGS, **inputs.NODE_CLASS_MAPPINGS, **attention_node.NODE_CLASS_MAPPINGS, **small_node.NODE_CLASS_MAPPINGS, **prompt_node.NODE_CLASS_MAPPINGS}
    NODE_DISPLAY_NAME_MAPPINGS = {**nodes.NODE_DISPLAY_NAME_MAPPINGS, **inputs.NODE_DISPLAY_NAME_MAPPINGS, **attention_node.NODE_DISPLAY_NAME_MAPPINGS, **small_node.NODE_DISPLAY_NAME_MAPPINGS, **prompt_node.NODE_DISPLAY_NAME_MAPPINGS}
    try:
        from .engine import continued, official, scenes
        NODE_CLASS_MAPPINGS = {**NODE_CLASS_MAPPINGS, **official.NODE_CLASS_MAPPINGS, **continued.NODE_CLASS_MAPPINGS, **scenes.NODE_CLASS_MAPPINGS}
        NODE_DISPLAY_NAME_MAPPINGS = {**NODE_DISPLAY_NAME_MAPPINGS, **official.NODE_DISPLAY_NAME_MAPPINGS, **continued.NODE_DISPLAY_NAME_MAPPINGS, **scenes.NODE_DISPLAY_NAME_MAPPINGS}
    except Exception as e:                          # the four main nodes do not need it
        logging.getLogger("MAGI-2 Home").warning("The nodes for ComfyUI's own KSampler are not available: %r", e)

    try:
        from .engine import generations, many_references, texts
        NODE_CLASS_MAPPINGS = {**NODE_CLASS_MAPPINGS, **texts.NODE_CLASS_MAPPINGS, **generations.NODE_CLASS_MAPPINGS, **many_references.NODE_CLASS_MAPPINGS}
        NODE_DISPLAY_NAME_MAPPINGS = {**NODE_DISPLAY_NAME_MAPPINGS, **texts.NODE_DISPLAY_NAME_MAPPINGS, **generations.NODE_DISPLAY_NAME_MAPPINGS, **many_references.NODE_DISPLAY_NAME_MAPPINGS}
    except Exception as e:                          # needs a ComfyUI with inputs that grow
        logging.getLogger("MAGI-2 Home").warning("The nodes with growing inputs are not available: %r", e)

    from importlib import import_module
    from pathlib import Path
    for _file in sorted(Path(__file__).absolute().parent.glob("*_node.py")):        # every other node has a file of its own: whoever adds one changes nothing here
        if _file.stem in ("attention_node", "prompt_node", "small_node"):
            continue
        try:
            _part = import_module("." + _file.stem, __package__)
            NODE_CLASS_MAPPINGS = {**NODE_CLASS_MAPPINGS, **_part.NODE_CLASS_MAPPINGS}
            NODE_DISPLAY_NAME_MAPPINGS = {**NODE_DISPLAY_NAME_MAPPINGS, **_part.NODE_DISPLAY_NAME_MAPPINGS}
        except Exception as e:                      # clips are made without it
            logging.getLogger("MAGI-2 Home").warning("%s is not available: %r", _file.stem.removesuffix("_node").replace("_", " ").capitalize(), e)

    try:
        from . import nodes_estimate
        NODE_CLASS_MAPPINGS = {**NODE_CLASS_MAPPINGS, **nodes_estimate.NODE_CLASS_MAPPINGS}
        NODE_DISPLAY_NAME_MAPPINGS = {**NODE_DISPLAY_NAME_MAPPINGS, **nodes_estimate.NODE_DISPLAY_NAME_MAPPINGS}
    except Exception as e:                          # clips are made without it
        logging.getLogger("MAGI-2 Home").warning("The time estimate is not available: %r", e)
    try:
        from .engine.trouble import watch
        watch(NODE_CLASS_MAPPINGS)                  # a node that fails writes a block for a report into the console
    except Exception as e:                          # clips are made without it
        logging.getLogger("MAGI-2 Home").warning("Errors will come without the block for a report: %r", e)
    try:
        from execution import PromptQueue
        from .engine.give_back import watch as watch_buttons, watch_runs as watch_others
        watch_buttons(PromptQueue)
        watch_others(PromptQueue)
    except Exception as e:                          # clips are made without it
        logging.getLogger("MAGI-2 Home").warning("Our RAM will not go back to other workflows, or with ComfyUI's button 'Unload Models': %r", e)
    try:
        from execution import PromptQueue
        from .engine.shown import watch as watch_runs
        watch_runs(PromptQueue)
    except Exception as e:                          # clips are made without it
        logging.getLogger("MAGI-2 Home").warning("'Save Clip' can't show how long a clip took: %r", e)
    try:
        from comfy import model_management as mm
        from .engine.give_back import watch_memory
        watch_memory(mm)
    except Exception as e:
        logging.getLogger("MAGI-2 Home").warning("Expert weights will not stay on the card between clips: %r", e)
    try:
        from .engine import drives
        drives.restore()
    except Exception as e:                          # only files on another drive would be missing
        logging.getLogger("MAGI-2 Home").warning("The folder on another drive is not in ComfyUI's list: %r", e)
    try:
        from .engine import anywhere
        anywhere.join()
        from server import PromptServer
        if getattr(PromptServer, "instance", None):
            anywhere.routes(PromptServer.instance, nodes.listed, nodes.why_not)
    except Exception as e:                          # only files that were added by their path would be missing
        logging.getLogger("MAGI-2 Home").warning("Files from other folders are not in the lists: %r", e)
    try:
        from server import PromptServer
        from .engine import updates
        if getattr(PromptServer, "instance", None):
            updates.routes(PromptServer.instance)
    except Exception as e:                          # clips are made without it
        logging.getLogger("MAGI-2 Home").warning("New versions will not be announced: %r", e)
    try:
        from server import PromptServer
        from .engine import scenes
        if getattr(PromptServer, "instance", None):
            scenes.routes(PromptServer.instance)
    except Exception as e:                          # clips are made without it
        logging.getLogger("MAGI-2 Home").warning("'Scenes' will not show how far it is: %r", e)
    try:
        from server import PromptServer
        from .engine import lora_use
        if getattr(PromptServer, "instance", None):
            lora_use.routes(PromptServer.instance, nodes._loras)
    except Exception as e:                          # clips are made without it
        logging.getLogger("MAGI-2 Home").warning("'Load LoRA' will not fill in what a LoRA asks for: %r", e)
    WEB_DIRECTORY = "./web"
    __all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
