"""ComfyUI nodes that run the full MAGI-2 on one home PC."""
if __package__:                                     # ComfyUI imports a package; the tests import the engine directly
    from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
    try:
        from .engine import official
        NODE_CLASS_MAPPINGS = {**NODE_CLASS_MAPPINGS, **official.NODE_CLASS_MAPPINGS}
        NODE_DISPLAY_NAME_MAPPINGS = {**NODE_DISPLAY_NAME_MAPPINGS, **official.NODE_DISPLAY_NAME_MAPPINGS}
    except Exception as e:                          # the four main nodes do not need it
        import logging
        logging.getLogger("MAGI-2 Home").warning("The nodes for ComfyUI's own KSampler are not available: %r", e)

    __all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
