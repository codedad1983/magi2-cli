"""编码提示词和参考素材，装载 VAE。显存借还都通过 ComfyUI 的模型管理。采样见 native.py。"""

from __future__ import annotations

import gc

import torch

from . import audio_vae, references, sequence, text, video_vae


def _mm():
    import comfy.model_management as mm

    return mm


def device():
    return _mm().get_torch_device()


def check_cancelled() -> None:
    _mm().throw_exception_if_processing_interrupted()


def free_all() -> None:
    """让 ComfyUI 里别的模型退出显存。"""
    mm = _mm()
    mm.unload_all_models()
    gc.collect()
    mm.soft_empty_cache()


@torch.inference_mode()
def encode_text(path, prompt: str, items) -> torch.Tensor:
    return text.encode(path, prompt, items)


def load_audio_vae(path, stats_path):
    from safetensors.torch import load_file

    return audio_vae.AudioVAE(path, load_file(str(stats_path)), device())


@torch.inference_mode()
def encode_references(items, use_video_audio: bool, video_vae_path, audio_vae_path, stats_path) -> sequence.References:
    refs = sequence.References()
    for item in items:
        if item.kind == "audio":
            refs.audios.append(references.audio_wave(item.path))
            refs.parents.append(-1)
        elif item.kind == "video":
            if use_video_audio and item.has_audio:
                refs.audios.append(references.audio_wave(item.path, own_track=True))
                refs.parents.append(sum(i.kind == "video" for i in items[: items.index(item)]))
    if refs.audios:
        vae = load_audio_vae(audio_vae_path, stats_path)
        refs.audios = [vae.encode(torch.from_numpy(wave)).cpu() for wave in refs.audios]
        del vae
    if any(i.kind != "audio" for i in items):
        vae = video_vae.VideoVAE(video_vae_path)
        for item in items:
            check_cancelled()
            if item.kind == "image":
                refs.images.append(vae.encode(references.image_frame(item.path)))
            elif item.kind == "video":
                refs.videos.append(vae.encode(references.video_frames(item.path)))
        del vae
    free_all()
    return refs


@torch.inference_mode()
def encode_first_frame(path, width: int, height: int, video_vae_path) -> torch.Tensor:
    latent = video_vae.VideoVAE(video_vae_path).encode(references.first_frame(path, width, height))
    free_all()
    return latent


def load_vaes(video_vae_path, audio_vae_path, stats_path):
    """(视频 VAE, 声音 VAE)，给原版的解码节点用。"""
    from . import native

    return video_vae.VideoVAE(video_vae_path).vae, native.AudioVAE(audio_vae_path, stats_path)


@torch.inference_mode()
def enlarge(samples, scale: float, first_path, video_vae_path) -> dict:
    """第一遍的结果 -> 第二遍的 latent。先还原成画面再放大：直接放大 latent 会撕裂人脸和细节。"""
    from . import native

    if not getattr(samples, "is_nested", False):
        raise ValueError("latent 不是 MAGI-2 的音视频 latent：请接第一遍采样器的输出")
    video, audio = samples.unbind()
    height, width = (max(4, round(n * scale)) * 16 for n in video.shape[-2:])
    vae = video_vae.VideoVAE(video_vae_path)
    small = vae.vae.decode(video).flatten(0, 1)  # [帧, 高, 宽, 3]
    check_cancelled()
    big = torch.empty(small.shape[0], height, width, 3)
    for i in range(0, small.shape[0], 8):
        part = small[i : i + 8].to(device()).movedim(-1, 1).float()
        part = torch.nn.functional.interpolate(part, size=(height, width), mode="bicubic", align_corners=False)
        big[i : i + 8] = part.clamp_(0, 1).movedim(1, -1).cpu()
    del small
    video = vae.vae.encode(big).float().cpu()
    del big
    first = None if first_path is None else vae.encode(references.first_frame(first_path, width, height))
    del vae
    free_all()
    return native.second_latent(video, audio.float().cpu(), first)
