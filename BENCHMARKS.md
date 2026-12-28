# MAGI-2 on desktop GPUs

These are ComfyUI text-to-video executions on rented single-GPU machines. Both use a **five-second request at 848 × 480**, 12.5 fps, 16 steps and stereo audio. The video decoder produces 65 frames, so the MP4 runs for 5.2 seconds. Every MP4 contains the graph that made it. The workflow and API downloads use the exact same settings.

| GPU | Transformer | ComfyUI total | Denoising | First step | Median of steps 2–16 | Sampled peak VRAM | Files |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| RTX 4090 | W4A8 ConvRot | **25m 32s** | 25m 14s | 88.8 s | 92.7 s | 12.50 GiB | [Forest rally MP4](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/benchmarks/rtx4090/rally.mp4) · [workflow](examples/benchmarks/rtx4090/rally-workflow.json) · [API](examples/benchmarks/rtx4090/rally-api.json) · [data](examples/benchmarks/rtx4090/rally-results.json) |
| RTX 5090 | W4A8 ConvRot | **31m 02s** | 30m 38s | 143.1 s | 111.7 s | 13.19 GiB | [Forest rally MP4](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/benchmarks/rtx5090/rally.mp4) · [workflow](examples/benchmarks/rtx5090/rally-workflow.json) · [API](examples/benchmarks/rtx5090/rally-api.json) · [data](examples/benchmarks/rtx5090/rally-results.json) |

Total time covers prompt encoding, loading, denoising, both decoders and MP4 export. It excludes environment setup, weights download time before submission and queueing. Denoising sums the 16 logged step durations. The VRAM column uses the highest sampled driver reading and can miss brief peaks.

The rally benchmark overlaps part of a background NVFP4 download. The canyon jump benchmark starts after both checkpoints are on disk. Different scenes use different transformer quantizations. This measures each machine as configured. It cannot isolate GPU or quantization speed.

## Reproduce the workload

- Use [ComfyUI](https://github.com/Comfy-Org/ComfyUI/commit/f0c5e28f8d8e083bff003c144175964b94e40eaf) and [the tested wrapper revision](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/commit/7fc1c9d) with CUDA PyTorch. The runs used PyTorch 2.8.0.dev20250319+cu128.
- Choose W4A8 ConvRot for the rally (seed 42) or NVFP4 for the canyon jump (seed 571). The two machines used the same prompt and seed for each scene. The [server examples](README.md#sample-renders) use the same scene prompts and seeds with different text weights and memory settings.
- Both desktops used [Unsloth Qwen3.5-27B Q4_K_M](https://huggingface.co/unsloth/Qwen3.5-27B-GGUF) for prompt encoding. Add `--text-encoder q4_k_m` to the [installer command](README.md#get-started).
- In **Block Swap** the runs used 16 experts, 512 tokens, prefetch and grouped multiplication enabled, a 24 GiB RAM cache and an 8 GiB VRAM cache. The decoder tile size was 512 px. On smaller systems reduce the caches before running these graphs.

## Storage and memory

| GPU | Host CPU | RAM limit | Single-stream disk read test |
| --- | --- | ---: | ---: |
| RTX 4090, 24 GB | Ryzen 9 7900 | 61 GB | 6.2–6.4 GB/s |
| RTX 5090, 32 GB | EPYC 9554 | 62 GB | 6.48 GB/s |

On the 4090, sampling the rally clip read **3.87 TB** over 16 steps. Steps 2–9 averaged 99.0 seconds and 2.43 GB/s while NVFP4 downloaded. Steps 11–16 averaged **87.8 seconds at 2.74 GB/s** after the download finished. Step 10 overlapped the end of the download.

On the 5090, the rally run read **3.89 TB** in total. The 12 steps after the download finished averaged **111.35 seconds at 2.17 GB/s**, with a mean GPU utilization of 27.5%. The faster GPU was waiting longer for data on this host.

The tests above read local storage directly. They give a reference for each drive. The sampler also spends time moving weights to the GPU, unpacking them and doing the matrix multiplications. Its effective read rate is the ComfyUI process's storage reads divided by the entire step duration.

With these caches a warm W4A8 step still read about **240 GB** on each host. At 2.5 GB/s that alone takes 96 seconds per step. If you have more system RAM, increasing the RAM cache can reduce repeated disk reads. The [memory guide](README.md#working-with-limited-vram) explains how to adjust it.
