"""Atomic MAGI-2. ComfyUI discovers this package without initializing CUDA."""
from .backend.paths import register_comfy_folders
from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

register_comfy_folders()
__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
