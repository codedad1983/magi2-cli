# 20 fps is a local experimental sampling rate. Reference videos keep their own clock.
GENERATION_FPS = (12.5, 20.0, 25.0)


def turing(device):
    """Turing can store BF16 data but cannot run native BF16 tensor-core GEMMs."""
    import torch
    return (torch.device(device).type == "cuda" and not torch.version.hip
            and torch.cuda.get_device_capability(device) == (7, 5))


def compute_dtype(device):
    import torch
    return torch.float16 if turing(device) else torch.bfloat16


def audio_stats_path(root):
    from pathlib import Path
    root = Path(root)
    name = "audio_latent_stats.safetensors"
    if (root / name).is_file():
        return root / name
    # The published W4A8 repository keeps this tiny file next to w4a8_sharded.
    if root.name.casefold() == "w4a8_sharded" and (root.parent / name).is_file():
        return root.parent / name
    raise FileNotFoundError(f"Missing {name} in {root}. For w4a8_sharded it can also sit beside the folder.")

