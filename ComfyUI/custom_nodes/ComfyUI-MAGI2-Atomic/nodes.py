"""ComfyUI adapter for Atomic MAGI-2. Keep the sampler interchangeable."""
import json
import math
import time
from .backend import paths
from .runner import sample_native, cache_plan, checkpoint_bits

MODELS = ("magi2_w3a8", "magi2_w4a8", "magi2_e8p_2bit.safetensors", "magi2_w1a8")
LORA = "magi2_dmd2_4step_preview_g0050.safetensors"
NATIVE = {"Native / MMA": "mma", "Native / MMA + fast RMS": "mma_fast", "Native / cuBLAS": "cublas",
          "Native / INT8 MoE (Q3, Q4)": "mma_i8", "Native / MMA + fused norms": "mma_fused"}
ENGINES = (*NATIVE, "Triton")
CATEGORY = "Atomic/MAGI-2"


def assets(kind, defaults):
    choices = paths.discover_models(kind)
    return list(dict.fromkeys([*defaults, *sorted(choices)]))


def asset(kind, name):
    if kind == "text_encoder" and name == "auto":
        return paths.resolve_asset(kind, name)
    value = paths.discover_models(kind).get(name)
    if value is None:
        raise FileNotFoundError(f"Missing registered MAGI-2 asset {kind}/{name}")
    return value.resolve()


class AtomicMagi2Encode:
    CATEGORY = CATEGORY
    FUNCTION = "encode"
    RETURN_TYPES = ("ATOMIC_MAGI_COND",)
    RETURN_NAMES = ("conditioning",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "text_encoder": (assets("text_encoder", ["auto"]),),
            "prompts": ("STRING", {"multiline": True, "default": "A tiny red panda in a yellow raincoat jumps in a puddle. Rain and splashing. No music."}),
        }, "optional": {"standalone_w4a8": ("BOOLEAN", {"default": False,
            "tooltip": "Run Qwen in its own process with the standalone comfy-kitchen defaults."})}}

    def encode(self, text_encoder, prompts, standalone_w4a8=False):
        from .backend import pipeline
        batch = pipeline.parse_prompt_batch(prompts, separator="---")
        if standalone_w4a8:
            from .runner import encode_standalone
            device = pipeline.get_device()
            pipeline.free_memory(device)
            return (encode_standalone(asset("text_encoder", text_encoder), batch, device, pipeline.check_interrupted),)
        return (pipeline.encode_text_batch(asset("text_encoder", text_encoder), batch, paths.find_magi2_code_dir()),)


class AtomicMagi2Sampler:
    CATEGORY = CATEGORY
    FUNCTION = "sample"
    RETURN_TYPES = ("ATOMIC_MAGI_LATENTS", "STRING")
    RETURN_NAMES = ("samples", "report_json")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "conditioning": ("ATOMIC_MAGI_COND",),
            "model": (assets("model", MODELS),),
            "engine": (list(ENGINES),),
            "width": ("INT", {"default": 640, "min": 64, "max": 2048, "step": 16}),
            "height": ("INT", {"default": 352, "min": 64, "max": 2048, "step": 16}),
            "fps": ([12.5, 25.0],),
            "seconds": ("FLOAT", {"default": 5., "min": 0.32, "max": 30., "step": .1}),
            "steps": ("INT", {"default": 16, "min": 1, "max": 100}),
            "seed": ("INT", {"default": 42, "min": 0, "max": 2**53-16, "control_after_generate": True}),
            "ram_cache_gib": ("INT", {"default": -1, "min": -1, "max": 1024, "tooltip": "-1 auto, 0 off"}),
            "vram_cache_gib": ("INT", {"default": -1, "min": -1, "max": 192, "tooltip": "-1 auto, 0 off"}),
            "lora": (assets("lora", ["Off", LORA]),),
            "strength": ("FLOAT", {"default": 1., "min": 0., "max": 2., "step": .05}),
        }, "optional": {"pinned_cache_gib": ("INT", {"default": 0, "min": 0, "max": 512,
            "tooltip": "Native only. Page-lock up to this many GiB of the RAM cache. 0 keeps it pageable."})}}

    def sample(self, conditioning, model, engine, width, height, fps, seconds, steps, seed,
               ram_cache_gib, vram_cache_gib, lora, strength, probe_steps=0, pinned_cache_gib=0):
        import torch
        from comfy.utils import ProgressBar
        from .backend import pipeline, trace, w4a8_ops
        if engine not in ENGINES:
            raise ValueError("Invalid sampler engine")
        if probe_steps and engine not in NATIVE:
            raise ValueError("Probes require the native executable")
        device = pipeline.get_device()
        if device.type != "cuda":
            raise RuntimeError("The sampler requires an NVIDIA GPU")
        model_path = asset("model", model)
        bits = checkpoint_bits(model_path)
        if NATIVE.get(engine) == "mma_i8" and bits not in (3, 4):
            raise ValueError("INT8 MoE requires Atomic W3A8 or W4A8")
        if not isinstance(pinned_cache_gib, int) or not 0 <= pinned_cache_gib <= 512:
            raise ValueError("Invalid pinned cache limit")
        texts = conditioning.get("texts") or [conditioning["text"]]
        tail = int(fps == 25.)
        t = 1 + max(0, math.ceil((seconds * fps - 1 - tail - 1e-6) / 4))
        audio = math.ceil((1 + 4*(t-1) + tail) / fps * 44100 / 1024)
        ntokens = sum(t * (width//16) * (height//16) + audio + x.shape[0] for x in texts)
        if engine != "Triton" and ntokens > 125000:
            raise ValueError("Native routing supports up to 125000 tokens per batch. Shorten the clip or reduce the batch.")
        if NATIVE.get(engine) == "mma_i8" and ntokens < 4096:
            raise ValueError("INT8 MoE requires at least 4096 tokens. Increase the clip size or use MMA.")
        pipeline.free_memory(device)
        free, _ = torch.cuda.mem_get_info(device)
        ram, vram = cache_plan(ram_cache_gib, vram_cache_gib, w4a8_ops._mem_available_bytes(), free, ntokens,
                               compact=NATIVE.get(engine, "").startswith("mma") and ntokens >= 4096)
        e8p = bits == 2 and engine == "Triton"
        if e8p:
            # E8P uses the original 128-expert streaming path with the corrected decoder.
            vram = min(vram_cache_gib if vram_cache_gib >= 0 else 22, max(0, int(free / 2**30) - 9))
        swap = pipeline.SwapConfig(vram_preset="Manual", experts_per_batch=128 if e8p else 256,
                                   token_chunk=1024 if e8p else 4096, ram_cache_gb=ram, vram_cache_gb=vram,
                                   prefetch=True, fast_grouped_mm=True, direct_io=True)
        pinned = min(ram, pinned_cache_gib) if engine in NATIVE else 0
        bundle = dict(model_path=model_path, code_dir=paths.find_magi2_code_dir(), swap=swap, pinned_cache_gib=pinned)
        if lora != "Off" and strength:
            bundle["loras"] = [{"path": asset("lora", lora), "strength": strength}]
        args = dict(width=width, height=height, fps=float(fps), seconds=seconds, steps=steps,
                    seed=seed, top_k=8, cache_mode="Off (Exact)", attention_backend="Flash H8",
                    sampler_name="euler", scheduler="magi2_shifted", video_shift=7., audio_shift=3.)
        pb = ProgressBar(probe_steps or steps)
        start = time.perf_counter()
        if engine == "Triton":
            meter = None if e8p else trace.Trace(None, 2, "Resident", bits)
            token = trace.CURRENT.set(meter)
            try:
                data = pipeline.sample_latents(bundle, conditioning, **args,
                    progress_cb=lambda cur, total, *a, **kw: pb.update_absolute(cur, total))
            finally:
                trace.CURRENT.reset(token)
            events = meter.steps if meter else []
        else:
            data, events = sample_native(bundle, conditioning, args, device,
                                         NATIVE[engine],
                                         lambda n: pb.update_absolute(n, probe_steps or steps), pipeline.check_interrupted, probe_steps)
        report = dict(probe_steps=probe_steps, engine=engine, model=model, bits=bits, clips=len(texts), tokens=ntokens,
                      elapsed_s=time.perf_counter()-start, params=args, lora=lora, strength=strength,
                      ram_cache_gib=ram, vram_cache_gib=vram, pinned_cache_gib=pinned, events=events)
        return data, json.dumps(report, ensure_ascii=False, allow_nan=False)


class AtomicMagi2Probe(AtomicMagi2Sampler):
    """Stop after one or two steps and return metrics. No video decoder is connected."""
    FUNCTION = "measure"
    OUTPUT_NODE = True
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("report_json",)

    @classmethod
    def INPUT_TYPES(cls):
        spec = super().INPUT_TYPES()
        spec["required"]["engine"] = (list(NATIVE),)
        spec["required"]["probe_steps"] = ("INT", {"default": 2, "min": 1, "max": 2})
        return spec

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def measure(self, probe_steps, **kwargs):
        if probe_steps not in (1, 2):
            raise ValueError("Choose one or two probe steps")
        _, report = self.sample(**kwargs, probe_steps=probe_steps)
        return {"ui": {"text": [report]}, "result": (report,)}


class AtomicMagi2Decode:
    CATEGORY = CATEGORY
    FUNCTION = "decode"
    RETURN_TYPES = ("IMAGE", "AUDIO", "FLOAT")
    RETURN_NAMES = ("images", "audio", "fps")
    OUTPUT_IS_LIST = (True, True, False)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "samples": ("ATOMIC_MAGI_LATENTS",),
            "video_decoder": (assets("video_decoder", ["turbo_vae"]),),
            "audio_decoder": (assets("audio_decoder", ["ear_vae"]),),
            "tile_size": ("INT", {"default": 0, "min": 0, "max": 2048, "step": 16}),
        }}

    def decode(self, samples, video_decoder, audio_decoder, tile_size):
        from .backend import pipeline
        return pipeline.decode_samples_batch(samples, asset("video_decoder", video_decoder),
                                             asset("audio_decoder", audio_decoder), tile_size=tile_size)


NODE_CLASS_MAPPINGS = {cls.__name__: cls for cls in (AtomicMagi2Encode, AtomicMagi2Sampler, AtomicMagi2Decode, AtomicMagi2Probe)}
NODE_DISPLAY_NAME_MAPPINGS = {
    "AtomicMagi2Encode": "Atomic MAGI-2 · Encode prompts",
    "AtomicMagi2Sampler": "Atomic MAGI-2 · Sample",
    "AtomicMagi2Decode": "Atomic MAGI-2 · Decode video + audio",
    "AtomicMagi2Probe": "Atomic MAGI-2 · Benchmark first steps",
}
