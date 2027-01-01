"""文字条件：Qwen3.5-27B 连同参考图片、视频一起读提示词，取第 62 层之后的特征（只取提示词那一段）。

模型的加载、量化和显存管理都用 ComfyUI 自带的实现，这里只负责按 MAGI-2 的格式拼输入。
"""

from __future__ import annotations

import torch

from . import references

# 训练时使用的固定格式，改一个字都会改变特征
RULES = (
    "以下是本次请求的参考素材。ref_N 是全局槽位编号；figure_N、video_N、\n"
    "audio_N 是各模态内的槽位编号。同一行两个编号指同一个参考槽位。\n"
    "请结合参考素材理解后面的 User Prompt。\n\n"
)
NAMES = {"image": "figure", "video": "video", "audio": "audio"}
IMAGE, VIDEO = "<|vision_start|><|image_pad|><|vision_end|>", "<|vision_start|><|video_pad|><|vision_end|>"
LAYER, WIDTH, MAX_TOKENS = 61, 5120, 16384


def _pixels(frames) -> torch.Tensor:
    return torch.from_numpy(frames.copy()).float().div_(255)


def message(items) -> tuple[str, list[dict]]:
    """(提示词之前的全部文字, 按出现顺序排列的图片/视频片段)。items：有 kind、path、seconds 的素材列表。"""
    text, visuals, counts = "<|im_start|>user\n" + RULES, [], dict.fromkeys(NAMES, 0)
    for number, item in enumerate(items, 1):
        counts[item.kind] += 1
        text += f"ref_{number} / {NAMES[item.kind]}_{counts[item.kind]}: "
        if item.kind == "image":
            text += IMAGE
            visuals.append({"type": "image", "data": _pixels(references.qwen_image(item.path)), "original_type": "image"})
        elif item.kind == "video":
            frames, fps = references.qwen_video(item.path, item.seconds)
            text += "<|vision_start|>"  # 官方用的处理器会在整段视频外面多留一对标记
            for i in range(0, len(frames), 2):  # 两帧一组，前面写这组的中点时间；落单的最后一帧用两次
                pair = [i, min(i + 1, len(frames) - 1)]
                text += f"<{sum(pair) / 2 / fps:.1f} seconds>{VIDEO}"
                visuals.append({"type": "video", "data": _pixels(frames[pair]), "size": frames.shape[1:3],
                                "original_type": "video"})
            text += "<|vision_end|>"
        else:
            text += "[音频素材]"
        text += "\n"
    return text + "User Prompt:", visuals


def tokenize(tokenizer, prompt: str, items) -> tuple[list, int]:
    """(ComfyUI 的 token 列表, 末尾有多少个 token 属于提示词段)。tokenizer 是 transformers 的分词器。"""
    before, visuals = message(items)

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    tail = encode(prompt)  # 提示词单独分词，不与前面的换行合并
    if len(tail) > MAX_TOKENS:
        raise ValueError(f"提示词太长：{len(tail)} 个 token，最多 {MAX_TOKENS}")
    tail += encode("<|im_end|>\n")
    places = {tokenizer.convert_tokens_to_ids(t) for t in ("<|image_pad|>", "<|video_pad|>")}
    pending = iter(visuals)
    head = [next(pending) if t in places else t for t in encode(before)] + encode("\n")
    if next(pending, None) is not None:
        raise RuntimeError("素材数量和占位符对不上")
    return [[(t, 1.0) for t in head + tail]], len(tail)


def encode(path, prompt: str, items) -> torch.Tensor:
    """[L, 5120] bf16，在内存里。"""
    import comfy.model_management as mm
    import comfy.sd

    clip = comfy.sd.load_clip(ckpt_paths=[str(path)])
    try:
        name = clip.cond_stage_model.clip_name
        if name != "qwen35_27b":
            raise ValueError(f"文本编码器必须是 Qwen3.5-27B，选中的文件是 {name}：{path}")
        inner = getattr(clip.tokenizer, clip.tokenizer.clip).tokenizer
        tokens, tail = tokenize(inner, prompt, items)
        clip.cond_stage_model.reset_clip_options()
        clip.load_model({name: tokens})
        clip.cond_stage_model.set_clip_options({"layer": LAYER, "execution_device": clip.patcher.load_device})
        out = clip.cond_stage_model.encode_token_weights({name: tokens})[0]
        feature = out[0, -tail:].to("cpu", torch.bfloat16)
    finally:
        clip.cond_stage_model.reset_clip_options()
        mm.unload_all_models()
        del clip
        mm.soft_empty_cache()
    if feature.shape != (tail, WIDTH) or not torch.isfinite(feature).all():
        raise RuntimeError("文本编码结果不正常，请检查文本编码器文件是否完整")
    return feature
