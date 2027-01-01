"""ComfyUI 节点：加载器（含三级内存规划）、素材面板、生成、输出。

推理由本目录的 engine/ 完成，对外是标准的 MODEL；采样、sigma、shift、解码用 ComfyUI 原版节点。
"""

from __future__ import annotations

import math
from dataclasses import replace

from . import assets, media as media_tools, tiering

ENGINE, MEDIA, CONTEXT = "FEIHOU_MAGI2_ENGINE", "FEIHOU_MAGI2_MEDIA", "FEIHOU_MAGI2_CONTEXT"
CATEGORY = "FeiHou/Easy MAGI-2"

MODE_AUTO, MODE_TEXT, MODE_FIRST, MODE_REFERENCE = "自动", "文生视频", "首帧图生视频", "参考生视频"
MODES = [MODE_AUTO, MODE_TEXT, MODE_FIRST, MODE_REFERENCE]
FOLLOW_IMAGE = "跟随第一张图"
ASPECTS = {"16:9": 16 / 9, "9:16": 9 / 16, "1:1": 1.0, "4:3": 4 / 3, "3:4": 3 / 4, "21:9": 21 / 9, FOLLOW_IMAGE: None}
FRAME_RATES = ("12.5", "15", "16", "20", "24", "25", "30")
RESOLUTIONS = {"352P（最快）": 640 * 352, "480P": 832 * 480, "540P": 896 * 512, "720P（最慢）": 1280 * 720}


def output_size(aspect: float, area: int) -> tuple[int, int]:
    """给定比例和面积档位，算出 16 的倍数的宽高（限制在 MAGI-2 接受的 64–2048）。"""
    aspect = min(max(aspect, 1 / 3), 3.0)
    snap = lambda v: int(min(2048, max(64, round(v / 16) * 16)))  # noqa: E731
    return snap(math.sqrt(area * aspect)), snap(math.sqrt(area / aspect))


# --------------------------------------------------------------------------- 规划


def read_hardware(torch=None, mm=None) -> tiering.Hardware:
    ram_free, ram_total = tiering.ram_status()
    hardware = tiering.Hardware(ram_free=ram_free, ram_total=ram_total)
    try:
        if torch is None:
            import torch
        if torch.cuda.is_available():
            device = mm.get_torch_device() if mm is not None else torch.device("cuda", torch.cuda.current_device())
            free, total = torch.cuda.mem_get_info(device)
            real = tiering.driver_vram_free(str(torch.cuda.get_device_properties(device).uuid))
            free = free if real is None else min(free, real)
            # 加上 PyTorch 自己留着没用的部分，那也是能马上用的
            free += torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
            hardware.vram_free, hardware.vram_total = int(free), int(total)
            hardware.gpu = torch.cuda.get_device_name(device)
    except Exception as exc:
        print(f"[Easy MAGI-2] 读取显卡信息失败：{exc}")
    return hardware


def plan_for(model, options: dict, tokens: int, hardware: tiering.Hardware | None = None) -> tiering.Plan:
    layout = tiering.read_layout(model) if model is not None else tiering.nominal_layout()
    return tiering.make_plan(
        layout, hardware or read_hardware(), tokens,
        mode=options["tier_mode"], vram_reserve_gb=options["vram_reserve_gb"], ram_reserve_gb=options["ram_reserve_gb"],
        disk_speed=tiering.known_speed(model.main if model else None),
        spinning=tiering.spins(model.main) if model else None,
    )


def make_model(engine: dict):
    """标准的 MODEL。分层计划等到真正开始采样时才定，按那时的空闲量来。"""
    import comfy.model_management as mm
    import comfy.patcher_extension

    from .engine import native

    loras, options = engine.get("loras", ()), dict(engine["options"])
    options["vram_reserve_gb"] += sum(path.stat().st_size for path, _ in loras) / tiering.GIB  # LoRA 整个放显存

    def planner(tokens: int) -> tiering.Plan:
        plan = plan_for(engine["model"], options, tokens, read_hardware(mm=mm))
        print("[Easy MAGI-2] 分层计划\n  " + plan.text().replace("\n", "\n  "), flush=True)
        if plan.refused:
            raise RuntimeError(f"没有开始生成：{plan.refused}")
        tiering.running = plan
        return plan

    def finished(_):
        tiering.running = None

    model = native.make_model(engine["model"], planner, tiering.LAYERS, loras=loras)
    model.add_callback(comfy.patcher_extension.CallbacksMP.ON_CLEANUP, finished)  # 完成、出错、取消都会走到
    return model


# --------------------------------------------------------------------------- 加载器


class FeiHouEasyMAGI2Loader:
    CATEGORY = CATEGORY
    RETURN_TYPES = (ENGINE,)
    RETURN_NAMES = ("magi2_engine",)
    OUTPUT_TOOLTIPS = ("接到「FeiHou Easy MAGI-2 生成」的 magi2_engine。",)
    FUNCTION = "load"
    DESCRIPTION = "选择 MAGI-2 的模型文件，并像 Strata / Basalt 那样把模型自动分到显存、内存和 NVMe 三级。"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": (assets.choices("model"), {"tooltip": "MAGI-2 主模型，负责生成画面和声音。放在 models/diffusion_models，文件名随意，格式自动识别，推荐 2bit 版（约 137 GB）。只含专家权重的模型会自动搭配目录里的骨干文件，缺了会提示。"}),
                "text_encoder": (assets.choices("text_encoder"), {"tooltip": "负责看懂提示词和参考素材的模型（Qwen3.5 27B，约 18 GB）。放在 models/text_encoders，文件名随意。"}),
                "video_vae": (assets.choices("video_vae"), {"tooltip": "把模型的计算结果还原成画面，用 Wan2.2 VAE（原名 wan2.2_vae.safetensors）。放在 models/vae，文件名随意。"}),
                "audio_vae": (assets.choices("audio_vae"), {"tooltip": "把模型的计算结果还原成声音，用 εar-VAE（原名 ear_vae_44k.pyt）。放在 models/vae，文件名随意。"}),
                "tier_mode": (tiering.MODES, {"tooltip": "模型太大，显存装不下，所以拆成 40 层分开放。自动分层：先放显存，再放内存，剩下的放硬盘，速度最快。内存不够用时选“省内存”或“最省”，会变慢，画面不受影响。"}),
                "vram_reserve_gb": ("FLOAT", {"default": 0, "min": 0, "max": 64, "step": 1, "round": 0.1,
                                              "tooltip": "节点会自动留够计算用的显存，这里填还要额外多留多少（GB），可以填小数。一般用 0；爆显存时填 2 左右再试，数字越大越安全，但会慢一些。"}),
                "ram_reserve_gb": ("FLOAT", {"default": 0, "min": 0, "max": 256, "step": 1, "round": 0.1,
                                             "tooltip": "节点会自动给系统留至少 12 GB 内存，这里填还要额外多留多少（GB），可以填小数。一般用 0；生成时电脑卡顿，或要同时开其他软件时往上加，数字越大越慢一些。"}),
            },
        }

    @classmethod
    def VALIDATE_INPUTS(cls, model=None, text_encoder=None, video_vae=None, audio_vae=None):
        return True  # 文件是否存在在运行时检查，那里能给出下载位置

    def load(self, model, text_encoder, video_vae, audio_vae, tier_mode, vram_reserve_gb, ram_reserve_gb):
        engine = {
            "model": assets.compose(assets.resolve("model", model)),
            "text_encoder": assets.resolve("text_encoder", text_encoder),
            "video_vae": assets.resolve("video_vae", video_vae),
            "audio_vae": assets.resolve("audio_vae", audio_vae),
            "options": {"tier_mode": tier_mode, "vram_reserve_gb": float(vram_reserve_gb), "ram_reserve_gb": float(ram_reserve_gb)},
        }
        assets.check_audio_vae(engine["audio_vae"])
        engine["audio_stats"] = assets.audio_stats(engine["model"], engine["audio_vae"])
        tiering.read_layout(engine["model"])  # 分片不全或选错文件，现在就报错
        return (engine,)


class FeiHouEasyMAGI2Lora:
    CATEGORY = CATEGORY
    RETURN_TYPES = (ENGINE,)
    RETURN_NAMES = ("magi2_engine",)
    OUTPUT_TOOLTIPS = ("接到「FeiHou Easy MAGI-2 生成」的 magi2_engine；要叠加几个 LoRA，就再接一个本节点。",)
    FUNCTION = "add"
    DESCRIPTION = "给 MAGI-2 加 LoRA，接在加载器和生成节点之间。只支持 MAGI-2 正式版的 LoRA，preview 版的不能用。"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "magi2_engine": (ENGINE, {"tooltip": "接「FeiHou Easy MAGI-2 加载器」，或另一个 LoRA 节点。"}),
                "lora": (assets.choices("lora"), {"tooltip": "放在 models/loras，名字里带 magi 的排在最前面。加速 LoRA 要同时把「基本调度器」的步数改成它要求的步数，例如 6。"}),
                "strength": ("FLOAT", {"default": 1.0, "min": -2.0, "max": 2.0, "step": 0.05, "tooltip": "LoRA 的强度。加速 LoRA 用 1；填 0 等于不加。"}),
            },
        }

    @classmethod
    def VALIDATE_INPUTS(cls, lora=None):
        return True  # 文件是否存在在运行时检查

    def add(self, magi2_engine, lora, strength):
        from .engine import checkpoint, lora as lora_tools, model as network

        if not strength:
            return (magi2_engine,)
        path = assets.resolve("lora", lora)
        count = lora_tools.check(path, checkpoint.read(magi2_engine["model"], tiering.LAYERS)[0], network.Shape().hidden)
        print(f"[Easy MAGI-2] LoRA {path.name}：{count} 个线性层，强度 {strength:g}", flush=True)
        return ({**magi2_engine, "loras": (*magi2_engine.get("loras", ()), (path, float(strength)))},)


# --------------------------------------------------------------------------- 生成


class _LastResult:
    """记住最近一次编码结果，只改种子、时长时不用重新编码。只存一份，体积很小。"""

    def __init__(self):
        self.key = self.value = None

    def get(self, key, build):
        if self.key != key:
            self.key = self.value = None
            self.value = build()
            self.key = key
        return self.value


_text_cache, _reference_cache, _frame_cache = (_LastResult() for _ in range(3))


def _stamp(path) -> tuple:
    import os

    stat = os.stat(path)
    return str(path), stat.st_size, stat.st_mtime_ns


def pick_mode(mode: str, items: list) -> tuple[object, list]:
    """返回 (首帧素材或 None, 参考素材列表)。"""
    images = [i for i in items if i.kind == "image"]
    if mode == MODE_TEXT:
        return None, []
    if mode == MODE_FIRST:
        if not images:
            raise ValueError("首帧图生视频需要至少一张图片：请在媒体节点的图片 1 号卡片上传首帧，并连到生成节点")
        return images[0], [i for i in items if i is not images[0]]
    if mode == MODE_REFERENCE and not items:
        raise ValueError("参考生视频需要至少一个素材：请连上媒体节点，并上传图片、视频或音频")
    return None, items


class FeiHouEasyMAGI2Media:
    CATEGORY = CATEGORY
    RETURN_TYPES = (MEDIA,)
    RETURN_NAMES = ("media",)
    OUTPUT_TOOLTIPS = ("接到「FeiHou Easy MAGI-2 生成」的 media。",)
    FUNCTION = "collect"
    DESCRIPTION = "MAGI-2 参考素材：9 图 3 视频 3 音频，点击或拖入上传。接到「FeiHou Easy MAGI-2 生成」的 media。"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "media_json": ("STRING", {"default": "", "hidden": True, "socketless": True}),
                "video_audio": ("BOOLEAN", {"default": True, "label_on": "一起参考", "label_off": "只看画面",
                                            "tooltip": "参考视频自带的声音是否也作为参考。"}),
            },
            "optional": {
                "h3_media": ("FEIHOU_H3_MEDIA", {"tooltip": "可接 Easy H3 的素材节点（只传连线进去的素材）。同一张卡片两边都有时用这里的。"}),
            },
        }

    @classmethod
    def IS_CHANGED(cls, media_json="", **_):
        return media_tools.signature(media_json)

    def collect(self, media_json, video_audio, h3_media=None):
        items = media_tools.merge(media_tools.parse_gallery(media_json), media_tools.items_from_h3(h3_media))
        return ({"items": items, "video_audio": bool(video_audio)},)


class FeiHouEasyMAGI2:
    CATEGORY = CATEGORY
    RETURN_TYPES = ("MODEL", CONTEXT)
    RETURN_NAMES = ("model", "magi2_context")
    OUTPUT_TOOLTIPS = ("MAGI-2 模型。可以先接 shift 和注意力加速节点，再接引导器和调度器。",
                       "接「FeiHou Easy MAGI-2 输出」。")
    FUNCTION = "generate"
    DESCRIPTION = "MAGI-2 生成设置：提示词和参数。采样用 ComfyUI 原版节点。参考素材接「FeiHou Easy MAGI-2 媒体」节点，提示词里用 @Image1 / @Video1 / @Audio1 引用。"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "magi2_engine": (ENGINE, {"tooltip": "接「FeiHou Easy MAGI-2 加载器」。"}),
                "prompt": ("STRING", {"default": "", "multiline": True, "tooltip": "描述想要的画面、动作和声音。连上媒体节点后，输入 @ 可以选择素材。", "placeholder": "写提示词；连上媒体节点后，输入 @ 选择素材"}),
                "mode": (MODES, {"tooltip": "自动：没有素材就文生视频，有素材就参考生视频。首帧图生视频：编号最小的图片作为第一帧，其余当参考。"}),
                "aspect": (list(ASPECTS), {"default": "16:9", "tooltip": "画面的宽高比例。"}),
                "resolution": (list(RESOLUTIONS), {"default": "352P（最快）", "tooltip": "越高越清晰，也越慢、越占显存。先用 352P 试效果，满意了再换高的。"}),
                "seconds": ("FLOAT", {"default": 5.0, "min": 1.0, "max": 15.0, "step": 0.5, "tooltip": "视频多少秒，1 到 15。越长越慢、越占显存。"}),
                "fps": (list(FRAME_RATES), {"default": "12.5", "tooltip": "每秒多少张画面。越高越流畅，计算量也按比例增加：25 约是 12.5 的两倍。官方只提供 12.5 和 25，其他帧率效果没有官方保证。"}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 2**63 - 1, "control_after_generate": True,
                                 "tooltip": "从输出节点的 noise 接到采样器。同样的种子和参数会得到同样的结果，想换一个结果就改种子。"}),
            },
            "optional": {
                "media": (MEDIA, {"tooltip": "接「FeiHou Easy MAGI-2 媒体」节点；不接就是文生视频。"}),
            },
        }

    def generate(self, magi2_engine, prompt, mode, aspect, resolution, seconds, fps, seed, media=None):
        from .engine import pipeline, sequence

        engine = magi2_engine
        if not str(prompt).strip():
            raise ValueError("提示词是空的")
        media = media or {"items": [], "video_audio": True}
        items = [replace(i) for i in media["items"]]  # 截取会改写路径，别动媒体节点缓存里的那份
        first, references = pick_mode(mode, items)
        final_prompt = media_tools.map_mentions(prompt, references, first)
        media_tools.prepare([i for i in (first, *references) if i is not None])
        width, height = output_size(self._aspect(aspect, first, references), RESOLUTIONS[resolution])
        fps, seconds, seed, video_audio = float(fps), float(seconds), int(seed), bool(media["video_audio"])

        vaes = engine["video_vae"], engine["audio_vae"], engine["audio_stats"]
        media_key = [(i.kind, _stamp(i.path)) for i in references]
        text_key = (final_prompt, media_key, _stamp(engine["text_encoder"]))
        cond = _text_cache.get(text_key, lambda: pipeline.encode_text(engine["text_encoder"], final_prompt, references))
        refs = first_latent = None
        if references:
            reference_key = (media_key, video_audio, *map(_stamp, vaes))
            refs = _reference_cache.get(reference_key, lambda: pipeline.encode_references(references, video_audio, *vaes))
        if first is not None:
            frame_key = (_stamp(first.path), width, height, _stamp(vaes[0]))
            first_latent = _frame_cache.get(frame_key, lambda: pipeline.encode_first_frame(first.path, width, height, vaes[0]))
        pipeline.free_all()

        frames, sounds = sequence.latent_lengths(seconds, fps)
        context = {
            "cond": cond, "refs": refs, "first_frame": first_latent, "first_path": first and first.path, "grid": (frames, height // 16, width // 16),
            "sounds": sounds, "seed": seed, "fps": fps, "vaes": vaes,
            "report": f"{width}x{height}，{seconds:g} 秒，{fps:g} 帧/秒，种子 {seed}\n实际提示词：{final_prompt}",
        }
        return make_model(engine), context

    @staticmethod
    def _aspect(aspect: str, first, references) -> float:
        value = ASPECTS[aspect]
        if value is not None:
            return value
        image = first or next((i for i in references if i.kind == "image"), None)
        if image is None:
            raise ValueError("画面比例选了“跟随第一张图”，但当前没有用到图片")
        from .engine.references import open_image

        width, height = open_image(image.path).size
        return width / height


class FeiHouEasyMAGI2Output:
    CATEGORY = CATEGORY
    RETURN_TYPES = ("CONDITIONING", "LATENT", "NOISE", "VAE", "VAE", "FLOAT", "STRING")
    RETURN_NAMES = ("positive", "latent", "noise", "video_vae", "audio_vae", "fps", "report")
    OUTPUT_TOOLTIPS = ("提示词和参考素材，接「基本引导器」的条件。", "空的音视频 latent，接采样器的 latent_image。",
                       "按生成节点的种子产生的噪波，接采样器的噪波。", "接「VAE 解码」，还原画面。",
                       "接「VAE 解码音频」，还原声音。", "视频的帧率，接视频合并节点的帧率，免得速度不对。",
                       "这次的尺寸、种子和实际提示词。")
    FUNCTION = "unpack"
    DESCRIPTION = "把生成节点的设置拆开，接到 ComfyUI 原版的采样和解码节点。"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"magi2_context": (CONTEXT, {"tooltip": "接「FeiHou Easy MAGI-2 生成」的 magi2_context。"})}}

    def unpack(self, magi2_context):
        from comfy_extras.nodes_custom_sampler import Noise_RandomNoise

        from .engine import native, pipeline

        c = magi2_context
        positive = [[c["cond"][None], {"magi2": {"fps": c["fps"], "refs": c["refs"]}}]]
        latent = native.make_latent(c["grid"], c["sounds"], c["first_frame"])
        return (positive, latent, Noise_RandomNoise(c["seed"]), *pipeline.load_vaes(*c["vaes"]), c["fps"], c["report"])



class FeiHouEasyMAGI2Second:
    CATEGORY = CATEGORY
    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("latent",)
    OUTPUT_TOOLTIPS = ("放大后的音视频 latent，接第二个采样器的 latent_image。声音第一遍已经完成，第二遍不会改动。",)
    FUNCTION = "enlarge"
    DESCRIPTION = "二次采样：把第一遍的小尺寸结果放大，交给第二个采样器补细节。第二遍用加速 LoRA 时 3 步，不用时 5 步。"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "magi2_context": (CONTEXT, {"tooltip": "接「FeiHou Easy MAGI-2 生成」的 magi2_context。"}),
                "latent": ("LATENT", {"tooltip": "接第一个采样器的输出。"}),
                "scale": ("FLOAT", {"default": 1.5, "min": 1.0, "max": 3.0, "step": 0.05,
                                    "tooltip": "宽和高各放大几倍。352P 放大 1.5 倍是 960x528，480P 放大 1.5 倍是 1280x720。越大越清晰，也越慢、越占显存。"}),
            }
        }

    def enlarge(self, magi2_context, latent, scale):
        from .engine import pipeline

        c = magi2_context
        return (pipeline.enlarge(latent["samples"], float(scale), c["first_path"], c["vaes"][0]),)


NODE_CLASS_MAPPINGS = {
    "FeiHouEasyMAGI2Loader": FeiHouEasyMAGI2Loader,
    "FeiHouEasyMAGI2Lora": FeiHouEasyMAGI2Lora,
    "FeiHouEasyMAGI2Media": FeiHouEasyMAGI2Media,
    "FeiHouEasyMAGI2": FeiHouEasyMAGI2,
    "FeiHouEasyMAGI2Output": FeiHouEasyMAGI2Output,
    "FeiHouEasyMAGI2Second": FeiHouEasyMAGI2Second,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "FeiHouEasyMAGI2Loader": "FeiHou Easy MAGI-2 加载器（三级内存）",
    "FeiHouEasyMAGI2Lora": "FeiHou Easy MAGI-2 LoRA",
    "FeiHouEasyMAGI2Media": "FeiHou Easy MAGI-2 媒体",
    "FeiHouEasyMAGI2": "FeiHou Easy MAGI-2 生成",
    "FeiHouEasyMAGI2Output": "FeiHou Easy MAGI-2 输出",
    "FeiHouEasyMAGI2Second": "FeiHou Easy MAGI-2 二采放大",
}
