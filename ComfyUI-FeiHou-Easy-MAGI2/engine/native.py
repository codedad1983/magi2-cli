"""把自带引擎包成 ComfyUI 的标准 MODEL / VAE，采样、sigma、shift、解码都交给原版节点。

模型权重不归 ComfyUI 管：第一次计算时按当时真实的空闲显存和内存分层装载，采样结束（或中断）就全部释放。

给加速节点留的接口：
- ``transformer_options["optimized_attention_override"]``：ComfyUI 通用的注意力替换，每次注意力都会经过它；
- ``diffusion_model.blocks.{0..39}.attn.forward``：用 ``add_object_patch`` 逐层整体替换。
"""

from __future__ import annotations

import gc

import comfy.conds
import comfy.latent_formats
import comfy.model_base
import comfy.model_management as mm
import comfy.model_patcher
import comfy.model_sampling
import comfy.nested_tensor
import comfy.patcher_extension
import comfy.supported_models_base
import comfy.utils
import torch
from comfy.ldm.modules import attention as comfy_attention

from . import audio_vae, model, sequence, store

VIDEO_SHIFT, AUDIO_SHIFT = 7.0, 3.0  # 官方数值

if not hasattr(comfy.model_sampling, "ModelSamplingAV"):
    raise RuntimeError("当前 ComfyUI 版本太旧，不支持音视频双 shift 采样，请先更新 ComfyUI")


def _int8():
    """ComfyUI 自带的 INT8 注意力；版本太旧或显卡不支持时为 None。"""
    function = comfy_attention.get_attention_function("comfy_kitchen_int8", None)
    kitchen = getattr(comfy_attention, "comfy_kitchen", None)
    return function if function and kitchen.int8_attention_is_available(mm.get_torch_device()) else None


def attend(q, k, v, heads, scale, options, bias=None):
    """没接注意力节点时用 INT8（比 PyTorch 自带的快得多，误差不到 1%），接了就听节点的。"""
    function = (_int8() if bias is not None else None) or comfy_attention.attention_pytorch
    return function(q, k, v, heads, mask=bias, skip_reshape=True, skip_output_reshape=True, scale=scale, transformer_options=options)


def _takes_bias(options) -> bool:
    chosen, int8 = (options or {}).get("optimized_attention_override"), _int8()
    if int8 is None:
        return False
    # ComfyUI「Model Attention Backend」选 comfy kitchen 时，会把 INT8 的专用入口挂在这个属性上
    entry = getattr(int8, "container_function", None)
    return chosen is None or (entry is not None and getattr(chosen, "container_function", None) is entry)


attend.takes_bias = _takes_bias


def _pinned_limit(planned: int) -> int:
    """和 ComfyUI 共用一个锁页上限，扣掉它已经锁住的；启动参数 --disable-pinned-memory 在这里同样有效。"""
    allowed = getattr(mm, "MAX_PINNED_MEMORY", None)  # 关闭时是 -1
    if allowed is None:
        return planned
    return max(0, min(planned, int(allowed - getattr(mm, "TOTAL_PINNED_MEMORY", 0))))


class Network(torch.nn.Module):
    """``source``：模型文件；``planner(token 数)`` 给出分层计划。"""

    dtype = torch.float32

    def __init__(self, source, planner, layers: int, shape: model.Shape = model.Shape(), loras=()):
        super().__init__()
        self.loras = loras
        self.source, self.planner, self.shape = source, planner, shape
        self.blocks = model.make_blocks(layers, shape, attend)
        self._store = self._budget = None
        self._sequences: dict = {}

    def _open(self, tokens: int) -> None:
        gc.collect()
        mm.soft_empty_cache()
        plan = self.planner(tokens)
        bar = comfy.utils.ProgressBar(max(1, sum(t != "disk" for t in plan.tiers)))

        def loading(done, total):
            mm.throw_exception_if_processing_interrupted()
            bar.update_absolute(done, max(1, total))
            if done % 5 == 0 or done == total:
                print(f"[Easy MAGI-2] 装载模型 {done}/{total} 层", flush=True)

        pinned = _pinned_limit(plan.pinned_limit)
        print(f"[Easy MAGI-2] 锁页内存最多用 {pinned / 1024**3:.1f} GB", flush=True)
        self._store = store.Store(self.source, plan.tiers, mm.get_torch_device(), pinned_limit=pinned, loras=self.loras)
        self._budget = model.Budget(*plan.budget)
        self._store.load(loading)

    def close(self) -> None:
        self._sequences.clear()
        if self._store is not None:
            self._store.close()
            self._store = None
            gc.collect()
            mm.soft_empty_cache()

    def forward(self, x, t, context=None, control=None, transformer_options={}, magi2=None, **_):
        """x = [视频 [1, 48, T, H, W], 声音 [1, 64, n]]，都在视频的时间表上；返回同样形状的速度。"""
        if magi2 is None:
            raise ValueError("条件不是 MAGI-2 的：请把「FeiHou Easy MAGI-2 输出」的 positive 接到引导器")
        if not isinstance(x, (list, tuple)) or len(x) != 2:
            raise ValueError("latent 不是 MAGI-2 的音视频 latent：请接「FeiHou Easy MAGI-2 输出」的 latent")
        if x[0].shape[0] != 1:
            raise ValueError("MAGI-2 一次只能生成一条视频")
        video, audio = x[0][0], x[1][0].T
        key = (id(magi2["source"]), tuple(video.shape), len(audio))
        tokens = self._sequences.get(key)
        if tokens is None:
            tokens = self._sequences[key] = sequence.Sequence(
                tuple(video.shape[1:]), magi2["source"]["fps"], len(audio), context[0], magi2["source"]["refs"] or sequence.References(), video.device)
        if self._store is None:
            self._open(tokens.total)
        if self._store.idle():
            sigmas = transformer_options.get("sample_sigmas")
            self._store.begin(1 if sigmas is None else max(1, len(sigmas) - 1))

        # 采样器只有一条（视频的）时间表，声音按自己的 shift 换算过去，再把速度换算回来。
        # mask 为 0 的位置是已经给定的内容（例如首帧），时间固定为 0。
        ratio, sigma = magi2["audio_scale"], t[0].float() / 1000
        masks = magi2["masks"]
        video_t = sigma.expand(video.shape[1]) if masks is None else sigma * masks[0]
        shared = sigma.expand(len(audio)) if masks is None else sigma * masks[1]
        factor = 1 / (shared + ratio * (1 - shared))
        audio_t = shared * factor
        sound = audio * factor[:, None]
        network = model.Transformer(self._store, self.shape, self._budget, self.blocks, transformer_options)
        dv, da = tokens.velocity(network, video, video_t, sound, audio_t, lambda layer: mm.throw_exception_if_processing_interrupted())
        if not (torch.isfinite(dv).all() and torch.isfinite(da).all()):
            raise RuntimeError("算出了无效数值，已停止（没有输出坏结果）。请检查模型文件是否完整；如果接了注意力加速节点，先去掉再试")
        da = sound * (1 - ratio) + da * (1 - audio_t + ratio * audio_t)[:, None]
        return [dv[None], da.T[None]]


class Payload(comfy.conds.CONDConstant):
    def can_concat(self, other):
        return False  # 每次只算一条


class Config(comfy.supported_models_base.BASE):
    sampling_settings = {"shift": VIDEO_SHIFT, "audio_shift": AUDIO_SHIFT}
    latent_format = comfy.latent_formats.Wan22

    def __init__(self):
        super().__init__({"disable_unet_model_creation": True})


class MAGI2(comfy.model_base.BaseModel):
    def __init__(self, network: Network):
        super().__init__(Config(), comfy.model_base.ModelType.FLOW_AV)
        self.diffusion_model = network

    def memory_required(self, input_shape, cond_shapes={}):
        return 1e30  # 让 ComfyUI 先把别的模型都挪走；自己要用多少由分层计划决定

    def scale_latent_inpaint(self, latent_image, **_):
        return latent_image

    def _audio_scale(self) -> float:
        return float(getattr(self.model_sampling, "audio_scale", 1.0))

    def _convert(self, latent, video, audio_scale: float):
        if latent.is_nested:
            parts = latent.unbind()
        elif self.latent_shapes is not None and len(self.latent_shapes) > 1:
            parts = comfy.utils.unpack_latents(latent, self.latent_shapes)
        else:
            return video(latent)
        parts = [video(parts[0]), parts[1] * audio_scale]
        return comfy.nested_tensor.NestedTensor(parts) if latent.is_nested else comfy.utils.pack_latents(parts)[0]

    def process_latent_in(self, latent):
        return self._convert(latent, self.latent_format.process_in, self._audio_scale())

    def process_latent_out(self, latent):
        return self._convert(latent, self.latent_format.process_out, 1 / self._audio_scale())

    def extra_conds(self, **kwargs):
        shapes, mask, out = kwargs.get("latent_shapes"), kwargs.get("denoise_mask"), {}
        if kwargs.get("cross_attn") is not None:
            out["c_crossattn"] = comfy.conds.CONDRegular(kwargs["cross_attn"])
        if shapes is not None and len(shapes) > 1:
            out["latent_shapes"] = comfy.conds.CONDConstant(shapes)
        if kwargs.get("magi2") is not None:
            masks = None
            if mask is not None and "latent_shapes" in out:
                masks = [m[0, 0].flatten().float() for m in comfy.utils.unpack_latents(mask, shapes)]
            out["magi2"] = Payload({"source": kwargs["magi2"], "audio_scale": self._audio_scale(), "masks": masks})
        return out


def make_model(source, planner, layers: int, shape: model.Shape = model.Shape(), loras=()):
    base = MAGI2(Network(source, planner, layers, shape, loras))
    patcher = comfy.model_patcher.ModelPatcher(base, load_device=mm.get_torch_device(), offload_device=mm.unet_offload_device())
    patcher.add_callback(comfy.patcher_extension.CallbacksMP.ON_CLEANUP, lambda p: p.model.diffusion_model.close())
    return patcher


def make_latent(grid, sounds: int, first_frame: torch.Tensor | None) -> dict:
    """空的音视频 latent；``first_frame`` [48, 1, H, W] 会固定成第一帧。"""
    nested = comfy.nested_tensor.NestedTensor
    video, audio = torch.zeros(1, 48, *grid), torch.zeros(1, 64, sounds)
    if first_frame is None:
        return {"samples": nested([video, audio])}
    video[:, :, :1] = comfy.latent_formats.Wan22().process_out(first_frame[None].float().cpu())
    mask = torch.ones(1, 1, *grid)
    mask[:, :, 0] = 0
    return {"samples": nested([video, audio]), "noise_mask": nested([mask, torch.ones(1, 1, sounds)])}


def second_latent(video: torch.Tensor, audio: torch.Tensor, first_frame: torch.Tensor | None) -> dict:
    """第二遍采样用的 latent：画面按 sigma 重新加噪再细化，声音已经完成，保持不动。"""
    latent = make_latent(video.shape[2:], audio.shape[-1], first_frame)
    if first_frame is not None:
        video = torch.cat([latent["samples"].unbind()[0][:, :, :1].to(video), video[:, :, 1:]], 2)
    mask = torch.ones(1, 1, *video.shape[2:]) if first_frame is None else latent["noise_mask"].unbind()[0]
    nested = comfy.nested_tensor.NestedTensor
    return {"samples": nested([video, audio]), "noise_mask": nested([mask, torch.zeros(1, 1, audio.shape[-1])])}


class AudioVAE:
    """给原版 ``VAEDecodeAudio`` 用。权重很小，解码时才装载，用完就放。"""

    audio_sample_rate = audio_sample_rate_output = audio_vae.RATE

    def __init__(self, path, stats_path):
        self.path, self.stats_path = path, stats_path

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        """[1, 64, n] -> [1, 采样点, 2]"""
        from . import pipeline

        device = mm.get_torch_device()
        mm.free_memory(4 << 30, device)
        with torch.inference_mode():
            vae = pipeline.load_audio_vae(self.path, self.stats_path)
            wave = vae.decode(latent[0].T).cpu()
        del vae
        mm.soft_empty_cache()
        return wave.T[None].clone()

    def decode_tiled(self, latent, **_):
        return self.decode(latent)
