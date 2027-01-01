"""视频潜变量：用 ComfyUI 自带的 Wan2.2 VAE（48 通道，时间 4 倍、空间 16 倍压缩），显存不够时它会自动分块。"""

from __future__ import annotations

import torch


class VideoVAE:
    def __init__(self, path):
        import comfy.latent_formats
        import comfy.sd
        import comfy.utils

        self.vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(path), safe_load=True))
        if self.vae.latent_channels != 48:
            raise ValueError(f"需要 Wan2.2 的 VAE（wan2.2_vae.safetensors），选中的文件不是：{path}")
        self.format = comfy.latent_formats.Wan22()

    def encode(self, frames) -> torch.Tensor:
        """[T, H, W, 3] uint8 -> [48, t, h, w]，归一化后的 fp32，在内存里。"""
        latent = self.vae.encode(torch.from_numpy(frames).float().div_(255))
        return self.format.process_in(latent.float().cpu())[0]
