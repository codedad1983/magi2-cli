"""Small process adapter. The denoising executable has no Python interpreter."""
import json
import math
import os
from pathlib import Path
import selectors
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent
GIB = 1 << 30


def checkpoint_bits(path):
    """Recognize the payload before invoking CUDA, independent of the file name."""
    from safetensors import safe_open
    key = "block.layers.2.mlp.moe_mlp.W_gate_up."
    if path.is_dir():
        idx = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
        shard = idx[key + "weight_s_channel"]
        if Path(shard).name != shard:
            raise ValueError("Invalid shard path")
        path = path / shard
    with safe_open(str(path), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        shape = lambda name: tuple(f.get_slice(key + name).get_shape())
        if key + "weight_idx" in keys:
            valid = (shape("weight_codebook_e8p") == (256, 8)
                     and shape("weight_signs") == shape("weight_idx") == (4096, 4096, 64)
                     and shape("weight_s_rel") == (4096, 4096, 8))
            if valid:
                return 2
        elif key + "weight_codebook" in keys:
            bits = {2: 1, 8: 3, 16: 4}.get(shape("weight_codebook")[0])
            if bits and shape("weight") == (4096, 4096, 64 * bits) and shape("weight_s_rel") == (4096, 4096, 32):
                return bits
    raise ValueError("Expected Atomic MAGI-2 W1A8, E8P, W3A8 or W4A8 expert banks")


def cache_plan(ram, vram, free_ram, free_vram, tokens, compact=False):
    # Reserve room for ComfyUI, allocator fragmentation, VAEs, pinned buffers
    # and residuals. A request can lower either limit. Zero disables a cache.
    spare = 12 + (4 if compact else 7) * max(1.0, tokens / 61000.)
    safe_vram = max(0, math.floor(free_vram / GIB - spare))
    safe_ram = max(0, math.floor(free_ram / GIB) - 30) if free_ram is not None else 0
    return (min(ram, safe_ram) if ram >= 0 else min(208, safe_ram),
            min(vram, safe_vram) if vram >= 0 else min(24, safe_vram))


def native_env(device_index, torch_lib, gemm, pinned_cache_gib=0):
    """Respect ComfyUI's visible device list, including UUID and MIG mappings."""
    env = os.environ.copy()
    visible = env.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        env["CUDA_VISIBLE_DEVICES"] = visible.split(",")[device_index].strip()
    else:
        env["CUDA_VISIBLE_DEVICES"] = str(device_index)
    paths = [ROOT / "build", torch_lib, *sorted((torch_lib.parent.parent / "nvidia").glob("*/lib"))]
    env["LD_LIBRARY_PATH"] = os.pathsep.join([str(p) for p in paths if p.is_dir()]
                                            + [s for s in env.get("LD_LIBRARY_PATH", "").split(os.pathsep) if s])
    env.setdefault("OMP_NUM_THREADS", str(min(12, os.cpu_count() or 1)))
    env.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    fast = gemm in ("mma_fast", "mma_i8", "mma_fused")
    env["ATOMIC_GEMM"] = "mma" if fast else gemm
    env["ATOMIC_RMS"] = "1" if fast else "0"
    env["ATOMIC_PIN_GIB"] = str(pinned_cache_gib)
    # An inherited experimental flag must not silently change a selected preset.
    for name in ("ATOMIC_STRIPE", "ATOMIC_INT8_EXPERTS", "ATOMIC_ROPE", "ATOMIC_NORM", "ATOMIC_H256", "ATOMIC_PROJ"):
        env.pop(name, None)
        if gemm == "mma_i8" or (gemm == "mma_fused" and name != "ATOMIC_INT8_EXPERTS"):
            env[name] = "1"
    return env


def run_events(command, env, progress, interrupt, terminal="done"):
    """Read JSON events, preserving cancellation even while the GPU has no output."""
    with tempfile.TemporaryFile() as err, selectors.DefaultSelector() as selector:
        proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=err, stdin=subprocess.DEVNULL,
                                env=env, bufsize=0)
        selector.register(proc.stdout, selectors.EVENT_READ)
        events = []
        try:
            pending = b""
            while True:
                interrupt()
                if not selector.select(timeout=0.25):
                    continue
                chunk = os.read(proc.stdout.fileno(), 65536)
                if not chunk:
                    break
                pending += chunk
                while b"\n" in pending:
                    line, pending = pending.split(b"\n", 1)
                    if not line:
                        continue
                    event = json.loads(line)
                    events.append(event)
                    if event["event"] == "step":
                        progress(event["step"])
                    if event["event"] != "initial_noise":
                        print("[Atomic MAGI-2]", line.decode("utf8"), flush=True)
            if proc.wait() or not events or events[-1]["event"] != terminal or pending:
                err.seek(0)
                raise RuntimeError("magi-denoise failed: " + err.read().decode("utf8", "replace")[-3500:])
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            proc.stdout.close()
        return events


def sample_native(bundle, cond, args, device, gemm, progress, interrupt, probe_steps=0):
    import torch
    from safetensors.torch import load_file, save_file
    exe = ROOT / "build" / "magi-denoise"
    if not exe.is_file():
        raise FileNotFoundError(f"Missing {exe}. Build the native engine using build.sh.")
    env = native_env(device.index if device.index is not None else torch.cuda.current_device(),
                     Path(torch.__file__).resolve().parent / "lib", gemm, bundle.get("pinned_cache_gib", 0))
    with tempfile.TemporaryDirectory(prefix="atomic-magi-") as tmp:
        src, dst = Path(tmp) / "inputs.safetensors", Path(tmp) / "latents.safetensors"
        texts = cond.get("texts") or [cond["text"]]
        save_file({str(i): t.detach().contiguous().cpu().clone() for i, t in enumerate(texts)}, str(src))
        swap = bundle["swap"]
        cmd = [str(exe), str(bundle["model_path"]), str(src), str(dst),
               *(str(args[k]) for k in ("width", "height", "fps", "seconds", "steps", "seed")),
               str(swap.vram_cache_gb), str(swap.ram_cache_gb)]
        for adapter in bundle.get("loras", []):
            cmd.extend([str(adapter["path"]), str(adapter["strength"])])
        if probe_steps:
            if probe_steps not in (1, 2) or probe_steps > args["steps"]:
                raise ValueError("A probe supports one or two steps within the schedule")
            cmd.extend(["--probe-steps", str(probe_steps)])
        events = run_events(cmd, env, progress, interrupt, "probe_done" if probe_steps else "done")
        count = probe_steps or args["steps"]
        if [e["step"] for e in events if e["event"] == "step"] != list(range(1, count + 1)):
            raise RuntimeError("Incomplete trajectory")
        latents = load_file(str(dst))
        if len(latents) != 2 * len(texts) or not all(torch.isfinite(t).all() for t in latents.values()):
            raise RuntimeError("Invalid native latents")
        batch = {k: [latents[k + str(i)].clone() for i in range(len(texts))]
                 for k in ("video_lats", "audio_lats")}
        batch.update(video_lat=batch["video_lats"][0], audio_lat=batch["audio_lats"][0],
                     model_path=bundle["model_path"], code_dir=bundle["code_dir"], batch_size=len(texts),
                     width=args["width"], height=args["height"], fps=args["fps"], recommended_tile_size=0)
        return batch, events


def encode_standalone(encoder, prompts, device, interrupt):
    """Call W4A8 in a fresh process. Do not mutate ComfyUI's backend preferences."""
    import sys
    import torch
    from safetensors.torch import load_file
    from .backend import paths

    if device.type != 'cuda' or not encoder.is_file() or encoder.suffix.lower() != '.safetensors':
        raise ValueError('Standalone encoding expects Qwen W4A8 on CUDA')
    tokenizer = paths.find_tokenizer_dir(encoder, paths.find_magi2_code_dir())
    env = native_env(device.index if device.index is not None else torch.cuda.current_device(),
                     Path(torch.__file__).resolve().parent / 'lib', 'mma')
    with tempfile.TemporaryDirectory(prefix='atomic-qwen-') as tmp:
        spec, output = Path(tmp)/'request.json', Path(tmp)/'embeddings.safetensors'
        spec.write_text(json.dumps(dict(encoder=str(encoder), tokenizer=str(tokenizer), prompts=prompts)))
        run_events([sys.executable, str(ROOT/'encoder_worker.py'), str(spec), str(output)],
                   env, lambda n: None, interrupt)
        items = load_file(str(output))
        texts = [items[str(i)] for i in range(len(prompts))]
        if not all(t.ndim == 2 and t.shape[1] == 5120 and torch.isfinite(t).all() for t in texts):
            raise ValueError('Invalid Qwen features')
    return dict(text=texts[0], texts=texts, prompt=prompts[0], prompts=prompts)
