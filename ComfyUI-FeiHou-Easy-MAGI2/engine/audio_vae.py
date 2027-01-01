"""εar-VAE：44.1 kHz 立体声 <-> 每 1024 个采样点一行、64 通道的潜变量。

结构参数来自公开的权重（Eps-Acoustic-Revolution-Lab/EAR_VAE，Apache-2.0）：五级卷积编解码，
解码前过两层小 Transformer。这里直接按权重名计算，不搭建模块。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

STRIDES = (2, 4, 4, 4, 8)
RATE = 44100
FILE = "ear_vae_44k.pyt"
MARK = "transformers.rotary_pos_emb.inv_freq"  # 只有这个 VAE 才有的权重


def read(path, mmap: bool = False) -> dict:
    if str(path).lower().endswith((".safetensors", ".sft")):
        from safetensors.torch import load_file

        return load_file(str(path))
    return torch.load(path, map_location="cpu", weights_only=True, mmap=mmap)


def _fold(state: dict) -> dict:
    """weight_norm 存的是方向 v 和长度 g，合成普通权重。"""
    out = {}
    for name, value in state.items():
        if name.endswith(".weight_v"):
            key, value = name[: -len("_v")], value.float()
            norm = value.flatten(1).norm(dim=1).view(-1, *[1] * (value.dim() - 1))
            out[key] = value * (state[key + "_g"].float() / norm)
        elif not name.endswith(".weight_g"):
            out[name] = value.float()
    return out


class AudioVAE:
    def __init__(self, path, stats: dict, device):
        state = read(path)
        self.w = {k: v.to(device) for k, v in _fold(state).items()}
        self.mean, self.std = (stats[k].float().to(device).view(1, -1, 1) for k in ("mean", "std"))
        self.device = device

    def _snake(self, x, key):
        alpha, beta = (self.w[f"{key}.{n}"].exp()[None, :, None] for n in ("alpha", "beta"))
        return x + torch.sin(x * alpha).pow(2) / (beta + 1e-9)

    def _conv(self, x, key, up=False, **options):
        run = F.conv_transpose1d if up else F.conv1d
        return run(x, self.w[f"{key}.weight"], self.w.get(f"{key}.bias"), **options)

    def _residual(self, x, key):
        """三个残差单元，空洞 1、3、9。"""
        for n, dilation in enumerate((1, 3, 9)):
            unit = f"{key[0]}.{key[1] + n}.layers"
            y = self._conv(self._snake(x, f"{unit}.0"), f"{unit}.1", dilation=dilation, padding=3 * dilation)
            x = x + self._conv(self._snake(y, f"{unit}.0"), f"{unit}.3")
        return x

    def _attend(self, x):
        """[1, n, 64]：两层自注意力 + SwiGLU，头宽 32，全维旋转位置编码。"""
        n, dim = x.shape[1:]
        rate = self.w["transformers.rotary_pos_emb.inv_freq"]
        angle = torch.arange(n, device=x.device, dtype=torch.float32)[:, None] * rate[None]
        cos, sin = torch.cat([angle.cos()] * 2, -1), torch.cat([angle.sin()] * 2, -1)

        def turn(t):
            a, b = t.chunk(2, -1)
            return t * cos + torch.cat([-b, a], -1) * sin

        for i in range(2):
            key = f"transformers.layers.{i}"

            def norm(t, name):
                return F.layer_norm(t, (dim,), self.w[f"{key}.{name}.gamma"], self.w.get(f"{key}.{name}.beta"))

            q, k, v = (t.view(1, n, -1, 32).transpose(1, 2) for t in
                       F.linear(norm(x, "pre_norm"), self.w[f"{key}.self_attn.to_qkv.weight"]).chunk(3, -1))
            y = F.scaled_dot_product_attention(turn(q), turn(k), v).transpose(1, 2).reshape(1, n, dim)
            x = x + F.linear(y, self.w[f"{key}.self_attn.to_out.weight"])
            y, gate = F.linear(norm(x, "ff_norm"), self.w[f"{key}.ff.ff.0.proj.weight"], self.w[f"{key}.ff.ff.0.proj.bias"]).chunk(2, -1)
            x = x + F.linear(y * F.silu(gate), self.w[f"{key}.ff.ff.2.weight"], self.w[f"{key}.ff.ff.2.bias"])
        return x

    @torch.no_grad()
    def encode(self, wave: torch.Tensor) -> torch.Tensor:
        """[2, S] -> [S / 1024, 64]，取后验均值并归一化。"""
        x = self._conv(wave[None].float().to(self.device), "encoder.layers.0", padding=3)
        for i, stride in enumerate(STRIDES):
            key = f"encoder.layers.{i + 1}.layers"
            x = self._snake(self._residual(x, (key, 0)), f"{key}.3")
            x = self._conv(x, f"{key}.4", stride=stride, padding=(stride + 1) // 2)
        last = len(STRIDES) + 1
        x = self._conv(self._snake(x, f"encoder.layers.{last}"), f"encoder.layers.{last + 1}", padding=1)
        return ((x.chunk(2, 1)[0] - self.mean) / self.std)[0].T

    @torch.no_grad()
    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        """[n, 64] -> [2, n * 1024]。"""
        x = latent.T[None].float().to(self.device) * self.std + self.mean
        x = self._conv(self._attend(x.transpose(1, 2)).transpose(1, 2), "decoder.layers.0", padding=3)
        for i, stride in enumerate(reversed(STRIDES)):
            key = f"decoder.layers.{i + 1}.layers"
            x = self._conv(self._snake(x, f"{key}.0"), f"{key}.1", up=True, stride=stride, padding=(stride + 1) // 2)
            x = self._residual(x, (key, 2))
        last = len(STRIDES) + 1
        return self._conv(self._snake(x, f"decoder.layers.{last}"), f"decoder.layers.{last + 1}", padding=3)[0]
