# MAGI-2 on desktop GPUs

These are ComfyUI text-to-video executions on rented single-GPU machines. Both use a **five-second request at 848 × 480**, 12.5 fps, 16 steps and stereo audio. The video decoder produces 65 frames, so the MP4 runs for 5.2 seconds. Every MP4 contains the graph that made it. The workflow and API downloads use the exact same settings.

| GPU | Transformer | ComfyUI total | Denoising | First step | Median of steps 2–16 | Sampled peak VRAM | Files |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| RTX 4090 | NVFP4 | **21m 13s** | 20m 48s | 85.7 s | 77.5 s | 12.41 GiB | [Avalanche MP4](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/benchmarks/rtx4090/avalanche.mp4) · [workflow](examples/benchmarks/rtx4090/avalanche-workflow.json) · [API](examples/benchmarks/rtx4090/avalanche-api.json) · [data](examples/benchmarks/rtx4090/avalanche-results.json) |
| RTX 5090 | NVFP4 | **29m 44s** | 29m 17s | 118.6 s | 110.0 s | 13.08 GiB | [Rooftop pursuit MP4](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/benchmarks/rtx5090/pursuit.mp4) · [workflow](examples/benchmarks/rtx5090/pursuit-workflow.json) · [API](examples/benchmarks/rtx5090/pursuit-api.json) · [data](examples/benchmarks/rtx5090/pursuit-results.json) |
| RTX 4090 | W4A8 ConvRot | **25m 32s** | 25m 14s | 88.8 s | 92.7 s | 12.50 GiB | [Forest rally MP4](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/benchmarks/rtx4090/rally.mp4) · [workflow](examples/benchmarks/rtx4090/rally-workflow.json) · [API](examples/benchmarks/rtx4090/rally-api.json) · [data](examples/benchmarks/rtx4090/rally-results.json) |
| RTX 5090 | W4A8 ConvRot | **31m 02s** | 30m 38s | 143.1 s | 111.7 s | 13.19 GiB | [Forest rally MP4](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/benchmarks/rtx5090/rally.mp4) · [workflow](examples/benchmarks/rtx5090/rally-workflow.json) · [API](examples/benchmarks/rtx5090/rally-api.json) · [data](examples/benchmarks/rtx5090/rally-results.json) |

Total time covers prompt encoding, loading, denoising, both decoders and MP4 export. It excludes environment setup, weights download time before submission and queueing. Denoising sums the 16 logged step durations. The VRAM column uses the highest sampled driver reading and can miss brief peaks.

The rally benchmark overlaps part of a background NVFP4 download. The NVFP4 benchmarks start with both checkpoints on disk and use different scenes. This measures each machine as configured. It cannot isolate GPU or quantization speed.

## SN-QTIP-LDLQ-258 and SwiGLU-535 at 25 fps (1× RTX 5090)

End-to-end ComfyUI text-to-video renders on one **RTX 5090 (32 GB)** using **automatic Block Swap settings** (`0 / 0 / -1 / -1`, `O_DIRECT` aligned streaming, layer-striped VRAM/RAM caching, Head-0 prefetch, and INT8 Tensor Core kernels) with **5.0 s at 848 × 480, 25.0 fps** (126 frames, 5.04 s, **51,221 tokens** — ~1.87× the token count of the 12.5 fps runs above), 16 steps, and stereo audio.

| GPU | Transformer | Size | FPS / Tokens | ComfyUI total | Denoising (16 st) | Step 1 (cold) | Steps 2–16 (avg / med) | Warm disk read / st | Cached (RAM / VRAM) | Peak VRAM |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX 5090 | **SN-QTIP-LDLQ-258** | 144.8 GiB | 25 fps · 51,221 | **19m 30s** | 17m 57s | 152.1 s | **61.7 s** / 61.1 s | 83.67 GB | 51.29 / 15.24 GiB | 24.00 GiB |
| RTX 5090 | **SwiGLU-535** | 256.8 GiB | 25 fps · 51,221 | **24m 32s** | 23m 35s | 137.2 s | **85.2 s** / 84.7 s | 228.46 GB | 28.62 / 15.24 GiB | 25.48 GiB |

- **Workload & host details:** Same prompt and seed (`42`), `Qwen3.5-27B-Q8_0.gguf`, `tile_size=512`, `keep_cache=False`, PyTorch `2.9.1+cu128`, Triton `3.5.1`, ComfyUI `b123640`, wrapper `30f29c4`. Host NVMe measured `3.39 GB/s` (12-thread `O_DIRECT`, `1.23 GB/s` 1-thread) — roughly half the `6.48 GB/s` drive in the earlier 12.5 fps 5090 table above — with an `87.5 GiB` cgroup RAM limit (`~85.5 GiB` available for `LDLQ-258`, `~55 GiB` available for `SwiGLU-535`) and a 27.2-vCPU cgroup quota.
- **Per-step streaming telemetry:** `LDLQ-258` ran `O_DIRECT | SN-QTIP-L12 INT8 TC` with `70 VRAM / 206 Pinned RAM / 300 Disk` striped across 576 MoE heads (`7.25–9.65 s` GPU wait per step; range `60.3–64.1 s/step`). `SwiGLU-535` ran `O_DIRECT | SwiGLU-535 fused INT8 TC` with `37 VRAM / 52 Pinned RAM / 487 Disk` (`19.73–26.26 s` GPU wait per step; range `83.0–90.5 s/step`).
- **Pinned-allocator headroom note:** On the `30f29c4` `LDLQ-258` run, PyTorch’s power-of-2 pinned `CachingHostAllocator` overhead (`1.5×–1.7×` physical `shmem`) triggered the host headroom stop at `51.29 GiB` pinned (out of `59.5 GiB` planned). The updated wrapper caps automatic pinned cache size and spills excess host weights into pageable RAM, allowing hosts to utilize their full RAM budget (and caching 100% of `LDLQ-258` with 0 GB disk reads on `192–256 GB` RAM desktops).

## Reproduce the workload

- Use [ComfyUI](https://github.com/Comfy-Org/ComfyUI/commit/f0c5e28f8d8e083bff003c144175964b94e40eaf) and [the tested wrapper revision](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/commit/7fc1c9d) with CUDA PyTorch. The runs used PyTorch 2.8.0.dev20250319+cu128.
- The W4A8 ConvRot rally clips use seed 42. The NVFP4 clips use different prompts and seeds for each machine. The exact text and settings are embedded in the workflows. For other scenes and memory settings, see the [server examples](README.md#sample-renders).
- Both desktops used [Unsloth Qwen3.5-27B Q4_K_M](https://huggingface.co/unsloth/Qwen3.5-27B-GGUF) for prompt encoding. Add `--text-encoder q4_k_m` to the [installer command](README.md#get-started).
- In **Block Swap** the runs used 16 experts, 512 tokens, prefetch and grouped multiplication enabled, a 24 GiB RAM cache and an 8 GiB VRAM cache. The decoder tile size was 512 px. On smaller systems reduce the caches before running these graphs.

## Storage and memory

| GPU | Host CPU | RAM limit | Single-stream disk read test |
| --- | --- | ---: | ---: |
| RTX 4090, 24 GB | Ryzen 9 7900 | 61 GB | 6.2–6.4 GB/s |
| RTX 5090, 32 GB | EPYC 9554 | 62 GB | 6.48 GB/s |

On the 4090, sampling the rally clip read **3.87 TB** over 16 steps. Steps 2–9 averaged 99.0 seconds and 2.43 GB/s while NVFP4 downloaded. Steps 11–16 averaged **87.8 seconds at 2.74 GB/s** after the download finished. Step 10 overlapped the end of the download.

On the 5090, the rally run read **3.89 TB** in total. The 12 steps after the download finished averaged **111.35 seconds at 2.17 GB/s**, with a mean GPU utilization of 27.5%. The lower utilization and process read rate point to a data supply bottleneck on this host.

The tests above read local storage directly. They give a reference for each drive. The sampler also spends time moving weights to the GPU, unpacking them and doing the matrix multiplications. Its effective read rate is the ComfyUI process's storage reads divided by the entire step duration.

With these caches a warm W4A8 step still read about **240 GB** on each host. At 2.5 GB/s that alone takes 96 seconds per step. If you have more system RAM, increasing the RAM cache can reduce repeated disk reads. The [memory guide](README.md#working-with-limited-vram) explains how to adjust it.

## Consumer GPU tests

On an **RTX 4070 Ti SUPER (16 GB)**, the updated wrapper took **9–15% less time per synthetic layer with SSD reads** and **10–19% less with the files in RAM**. All four outputs matched [the previous wrapper](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/commit/185fb57) bit for bit in the comparison pass. A full ComfyUI render also depends on the real weights, routing, storage throughput, overlap between layers and decoding. We haven't measured the end-to-end change on this card.

| Quant | SSD before | SSD after | In RAM before | In RAM after |
| --- | ---: | ---: | ---: | ---: |
| INT8 ConvRot | 173.5 ms | 158.0 ms | 97.0 ms | 87.0 ms |
| NVFP4 | 122.4 ms | 106.6 ms | 71.0 ms | 57.4 ms |
| INT4 ConvRot | 117.5 ms | 99.9 ms | 70.6 ms | 57.1 ms |
| W4A8 ConvRot | 129.6 ms | 117.7 ms | 73.6 ms | 59.4 ms |

The [layer benchmark](tests/bench_consumer_layer.py) generates one reduced mixture-of-experts layer with 4,096 tokens, a hidden size of 2,048 and four heads. Each head routes to eight of 32 experts. It uses eight experts per batch, 256 tokens per chunk, prefetch on and both wrapper weight caches off. Each number is the median of seven synchronized wall times after warmup, alternating which version ran first. The [SSD run](tests/results/consumer-layer-cold-4070ti-super.json) asked Linux to evict the temporary shard before each pass. Process read counters confirmed the full file was read each time. The [cached run](tests/results/consumer-layer-warm-4070ti-super.json) recorded zero storage reads.

The separate [attention test](tests/results/attention-4070ti-super.json) used 27,391 tokens, 64 query heads and eight key/value heads, matching a 480p workload. Reusing the query buffer cut peak allocations above the inputs from **476.5 to 16.75 MiB**. Median time stayed close to 296 ms and the output matched bit for bit. This measures the attention operation alone.

Other isolated tests cover the [text projection](tests/results/text-projection-4070ti-super.json), [branch inputs](tests/results/branch-inputs-4070ti-super.json) and [branch output](tests/results/branch-output-4070ti-super.json). At 256 tokens per chunk, copying the text projection once per step instead of seven times brought the 1,775-row projection down from 285 to 56 ms.

### Reproduce the consumer tests

Run from the repository root with a CUDA build of PyTorch and a local SSD for the temporary files. We used PyTorch 2.13.0 with CUDA 13.0 on Linux. The 2.5 GiB PyTorch allocation cap applies only to these synthetic checks. It does not establish a minimum VRAM requirement for generation. The tests download no weights and use up to 476 MB of temporary shard storage.

```bash
old=$(mktemp -d)
git archive 185fb57 backend | tar -xf - -C "$old"
python tests/bench_consumer_attention.py "$old/backend/attention.py" --repeats 7 --cap-gib 2.5
TMPDIR="$PWD" python tests/bench_consumer_layer.py "$old" --cap-gib 2.5
TMPDIR="$PWD" python tests/bench_consumer_layer.py "$old" --cap-gib 2.5 --cold
```

## How much still comes from disk?

On a **96 GB RTX PRO 6000 Blackwell** most of the 4-bit transformer can stay in a combination of system RAM and VRAM. During each step the sampler still transfers host-resident weights over PCIe. The 8-bit model puts much more pressure on storage.

The following logs show the actual packed cache sizes after the first step, in **GiB**. The first step also fills both caches. Each clip uses an 848 × 480 five-second request at 12.5 fps and 16 steps. Follow the links for the settings used in each run.

| Transformer | Workflow or data | Shards | RAM cache | VRAM cache | Outside both | First step | Median of steps 2–16 | Total |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| INT4 ConvRot | [Leviathan](examples/media/leviathan-workflow.json) | 228.04 | 151.97 | 75.00 | 1.07 | 267.6 s | 22.8 s | 11m 57s |
| NVFP4 | [Canyon jump](examples/media/downhill-workflow.json) | 253.55 | 178.47 | 74.00 | 1.08 | 156.6 s | 22.2 s | 8m 39s |
| W4A8 ConvRot | [Rain courtyard duel](examples/media/duel-workflow.json) | 256.09 | 176.00 | 79.00 | 1.09 | 144.4 s | 23.8 s | 8m 53s |
| INT8 ConvRot | [480p timing log](tests/results/int8-480p-streaming.json) | 452.48 | 180.00 | 76.00 | 196.48 | 421.1 s | 134.7 s | 42m 12s |

“Outside both” subtracts the two measured caches from the total shard size. It includes adapters, small tensors and file headers. The OS may keep some of these pages in memory, so the difference is an estimate of potential traffic. The process read counters above show actual storage activity. Different prompts, host storage and cache budgets affect the timings. Leave room for activations, the OS, ComfyUI and transfer buffers when sizing a cache.

The INT8 run spent **41m 30s denoising**. The first step took just over seven minutes. The final four averaged **116.6 seconds** as storage throughput improved. This run used an external file reader to prefetch upcoming shards, so the ComfyUI process alone accounts for only part of its storage traffic. These numbers describe the tested host and wrapper revision, including its initial cache fill.

### Full INT8 render with automatic settings

[ComfyUI workflow](examples/media/lagoon-workflow.json) · [Per-step measurements](tests/results/int8-automatic-720p.json) · [Play Lagoon](https://mesmer.tools/blog/magi-2#clip-lagoon)

On one **RTX PRO 6000 Blackwell 96 GB**, a five-second request at 1280 × 720 and 12.5 fps produced 65 frames and stereo sound in **39m 08s**. The [tested wrapper](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/commit/5f0f470) used the original BF16 Qwen, 16 sampling steps and the built-in file readers. All four memory controls were automatic. Cross-prompt cache retention was off.

The sampler saw 94.3 GiB of available VRAM. It selected 32 experts per batch, 1,024 tokens per chunk and eight file readers. The packed caches filled to **178 GiB in RAM and 78 GiB in VRAM**. The highest driver reading was 85.54 GiB, sampled every 200 ms.

| Sampling phase | Time | ComfyUI storage reads |
| --- | ---: | ---: |
| Step 1, filling the caches | 251.6 s | 491.42 GB |
| Median of steps 2–16 | 124.3 s | 210.12 GB |
| All 16 steps | 35m 21s | 3.64 TB |

Cold text encoding and loading took about 214 seconds before sampling began. This run used a different prompt and host configuration from the earlier clips. It verifies the complete automatic path, including the final video export. It does not isolate a speedup over manual tuning.

## INT8 kernel and memory checks

[Raw measurements](tests/results/int8-rtx-pro-6000.json) · [Tested code](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/tree/175c5fb)

These tests use real INT8 ConvRot weights from transformer layer 2, synthetic inputs and one RTX PRO 6000 Blackwell 96 GB. The GPU held 12.41 GiB of packed weights for that layer. Each number is the median of three runs after warmup. The control disables the grouped INT8 kernel, fused activation and rotation, and multi-head scheduling. Both paths use the same inputs and caching code.

| Input shape | Tokens | Experts / chunk | Control | Optimized | Time saved | Output cosine |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 848 × 480, 65 frames | 27,391 | 128 / 4096 | 435.5 ms | 381.0 ms | 12.5% | 0.9999891 |
| 1280 × 720, 125 frames | 115,768 | 64 / 2048 | 2696.8 ms | 2564.1 ms | 4.9% | 0.9999884 |

The optimized kernel applies each INT8 row scale after the dot product, which changes BF16 rounding. The cosine measures agreement with the control for this layer. Longer runs also depend on storage, routing, prompt length and codec costs.

A separate check asked for a large server configuration with 128 experts per batch, 4,096 tokens per chunk and 76 GiB of VRAM cache. The planner used the effective PyTorch allocator limit on the same GPU. To isolate temporary allocations the test ran the layer **without allocating the planned caches**.

| Allocator limit | Input | Selected experts / chunk | VRAM cache ceiling | Peak allocated | Peak reserved |
| ---: | --- | ---: | ---: | ---: | ---: |
| 5 GiB | 480p, 65 frames | 8 / 256 | 0 GiB | 2.61 GiB | 2.82 GiB |
| 8 GiB | 720p, 65 frames | 8 / 256 | 0 GiB | 5.78 GiB | 6.01 GiB |
| 24 GiB | 480p, 65 frames | 32 / 1024 | 11 GiB | 3.17 GiB | 3.87 GiB |
| 32 GiB | 480p, 65 frames | 32 / 1024 | 15 GiB | 3.17 GiB | 3.87 GiB |

All four cases returned finite tensors. The two smallest caps selected one-head-at-a-time routing. These checks cover one layer. For complete renders on physical desktop cards see the [4090 and 5090 results above](#magi-2-on-desktop-gpus).

### Reopening a sampler with cached weights

A separate [40-layer test](tests/results/int8-cache-reuse.json) on an RTX PRO 6000 Blackwell used a different set of synthetic input latents for each pass. Both passes ran 27,391 tokens with 128 experts per batch and 4,096 tokens per chunk. The second sampler reused 180 GiB of packed weights in RAM and 76 GiB in VRAM. It also inherited the list of byte ranges still needed from disk.

| INT8 ConvRot pass | Time | Storage reads | Peak CUDA allocation |
| --- | ---: | ---: | ---: |
| Fresh loader | 393.5 s | 451.1 GiB | 79.32 GiB |
| Same loader, new sampler | 170.5 s | 196.0 GiB | 79.33 GiB |

In this test, keeping the loader alive saved **223 seconds** on the first pass of another clip. Ordinary sampling already reuses the weights between steps of one clip. Both passes used two background file readers. They exclude text encoding, decoding and video export. Holding weights beyond the sampling stage also reduces memory for other models.

### Reading the next shard while the GPU works

In a [six-layer storage test](tests/results/int8-read-ahead.json), the wrapper ran real INT8 ConvRot layers 24–29 on synthetic 480p activations. Each pass began with cold files, 16 experts per batch, 512 tokens per chunk and no packed weight cache. Pinned transfers were enabled in every pass. The read-ahead runs also asked Linux to discard finished pages.

| Background file readers | Storage read | Elapsed | Peak allocated VRAM |
| ---: | ---: | ---: | ---: |
| 0 | 74.27 GiB | 107.37 s | 4.02 GiB |
| 2 | 74.55 GiB | 60.70 s | 5.27 GiB |
| 8 | 74.55 GiB | 50.68 s | 5.27 GiB |

These timings cover six uncached layers on one RTX PRO 6000 host. A full render also spends time on cached layers, prompt encoding and decoding. On multi-core Linux hosts the wrapper scales background readers by effective cgroup/affinity CPU count and available memory (up to 4 readers with ≥4 cores and ≥20 GiB, 6 readers with ≥8 cores and ≥40 GiB, and 8 readers on roomy server hosts with ≥16 cores, ≥48 GiB GPU memory and ≥128 GiB system memory).

### Direct pread staging, cross-head pipelining and multi-reader scaling on RTX 4090

[Raw 40-layer Step 1–2 measurements](tests/results/nvfp4-rtx4090-steps-ab.json) · [Benchmark script](tests/bench_4090.py)

Measured on one **RTX 4090 24 GB** (AMD EPYC 7452 host with a 10.2-vCPU cgroup quota, 93 GiB available RAM, PCIe Gen4 x16, PyTorch 2.4.1+cu124, Triton 3.0.0) using the real public **MAGI-2-NVFP4** checkpoint (272.25 GB) and 480p 5 s synthetic prompt features (`27,286`–`27,391` tokens), comparing commit `0a2481d` against the updated staging, cgroup-aware reader scaling, async page eviction and cross-head pipelining path:

| Workload (MAGI-2-NVFP4, 480p) | Settings | `0a2481d` | Updated | Speedup | Peak reserved VRAM |
| --- | --- | ---: | ---: | ---: | ---: |
| 40 layers, Step 1 (cold `/workspace`, 271.7 GB) | 16 exp / 512, 24 GiB RAM, 8 GiB VRAM | 578.95 s (0.47 GB/s) | **209.22 s** (1.30 GB/s) | **2.77×** | 11.57 → 11.56 GiB |
| 40 layers, Step 2 (warm cache, 237.3 GB) | 16 exp / 512, 24 GiB RAM, 8 GiB VRAM | 518.82 s (0.46 GB/s) | **179.84 s** (1.32 GB/s) | **2.88×** | 12.04 → 12.03 GiB |
| 2 real MoE layers on local NVMe (`/tmp`, 14.94 GB cold) | 16 exp / 512, no cache | 10.95 s (1.36 GB/s) | **4.03 s** (3.71 GB/s) | **2.72×** | 4.13 → 4.46 GiB |
| 2 real MoE layers on local NVMe (`/tmp`, 14.94 GB cold) | 32 exp / 1024, no cache | 10.95 s (1.36 GB/s) | **3.57 s** (4.19 GB/s) | **3.07×** | 4.13 → 4.63 GiB |
| 2 real MoE layers in page cache (14.94 GB warm) | 16 exp / 512, no cache | 7.82 s (1.91 GB/s) | **2.71 s** (5.50 GB/s) | **2.88×** | — |
| 2 real MoE layers in page cache (14.94 GB warm) | 32 exp / 1024, no cache | 7.82 s (1.91 GB/s) | **2.32 s** (6.43 GB/s) | **3.37×** | — |

The two-step 40-layer pass produced finite outputs matching `0a2481d` with **0.9999997** video cosine (`rel_l2 = 0.00072`) and **0.9999995** audio cosine (`rel_l2 = 0.00101`). With deterministic algorithms enabled on real NVFP4 layer 4, output tensors matched **bit-for-bit** (`bitwise_equal = True`, `rel_l2 = 0.0`). On the `/workspace` network volume, Step 1 + 15 × Step 2 projects **139.35 min → 48.45 min** (90.91 min saved); on local 6.8 GB/s NVMe, steady-state uncached MoE layer latency dropped from **4.78 s → 1.57 s** (`Swap(16, 512)`) and **1.45 s** (`Swap(32, 1024)`), projecting roughly **~52–56 s/step (~14–15 min for 16 steps)** vs **77.5 s/step (~21 min)** on the earlier local-NVMe RTX 4090 benchmark.

### Cross-GPU generalization, progressive eviction and fused ops on RTX 5080

[40-layer A/B vs `4ce06d8`](tests/results/rtx5080_4ce06d8_vs_cand.json) · [40-layer A/B vs `0a2481d`](tests/results/rtx5080_0a2481d_vs_cand.json) · [6-layer cold sweeps](tests/results/rtx5080_layers_r2.json)

Validated on a completely different GPU architecture and memory tier — one **RTX 5080 16 GB** (Blackwell `sm_120`, PCIe Gen4 x8 at 13.5 GB/s pinned H2D, AMD EPYC 75F3 with a 6.8-vCPU cgroup quota, 31 GB cgroup RAM / ~28 GiB available, 6.6 GB/s local NVMe, PyTorch 2.8.0.dev20250319+cu128, Triton 3.3.0) using the real public **MAGI-2-NVFP4** checkpoint (272.25 GB) and 480p 5 s synthetic prompt features (`27,286` tokens), cold-evicted before each run with quiet storage.

This update adds five hardware-agnostic automatic improvements on top of `4ce06d8`: (1) progressive per-slice `POSIX_FADV_DONTNEED` eviction during `BankReader` staging with dynamic `ShardWarmer` wakeup for modest-RAM hosts; (2) CPU-budgeted `readahead_workers()` (`w + copy_workers + 1 <= cores`) and 8 MiB warm chunks to avoid cgroup CFS throttling; (3) cuDNN SDPA (`_scaled_dot_product_cudnn_attention`) ahead of FlashAttention with automatic fallback; (4) fused Triton `rms_norm`, 4-stream `mHC` pre/post mixing, and attention gate scaling with automatic PyTorch fallback; and (5) un-chunked non-rotated `Projector.forward` and identity-permutation fast path in `_attention`.

| Revision (MAGI-2-NVFP4, 480p, 40 layers, cold local NVMe) | Cache (`RAM / VRAM`) | Measured Step 1 (271.7 GB) | Measured Step 2 (~249 GB) | Step 2 read rate | Peak VRAM (`alloc / res`) | Extrapolated 16-step (`S1 + 15×S2`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `0a2481d` (pre-optimization baseline) | 14.0 / 7.0 GiB | 324.09 s (0.84 GB/s) | 351.96 s (0.71 GB/s) | 0.71 GB/s | 9.69 / 10.64 GiB | 93.39 min |
| `4ce06d8` (Phase 1 `main`, `--auto`) | 14.25 / 7.12 GiB | 113.46 s (2.42 GB/s) | 100.14 s (2.48 GB/s) | 2.48 GB/s | 9.93 / 10.66 GiB | 26.93 min |
| **Updated** (`--auto`, Run 1) | 13.5 / 7.0 GiB | **96.65 s** (2.83 GB/s) | **73.16 s** (3.41 GB/s) | **3.41 GB/s** | **9.81 / 10.65 GiB** | **19.90 min** |
| **Updated** (`14 / 7 GiB`, Run 2) | 14.0 / 7.0 GiB | **97.29 s** (2.81 GB/s) | **73.11 s** (3.41 GB/s) | **3.41 GB/s** | **9.81 / 10.65 GiB** | **19.90 min** |

- **Generalization of `4ce06d8` vs `0a2481d` on RTX 5080**: **2.86×** faster on Step 1 (`324.09 s → 113.46 s`) and **3.51×** faster on Step 2 (`351.96 s → 100.14 s`), confirming the prior storage/staging changes generalize strongly to a 16 GB Blackwell card with 31 GB RAM.
- **Further gains over `4ce06d8` on RTX 5080**: **1.17×** faster on Step 1 (`113.46 s → 96.65–97.29 s`) and **1.37×** faster on Step 2 (`100.14 s → 73.11–73.16 s`, 0.07% run-to-run variance), extrapolating **7.03 min saved** over `4ce06d8` (and **73.49 min** over `0a2481d`) with slightly lower peak VRAM (`9.81` vs `9.93 GiB` allocated). On warm Layer 4 (in RAM), total layer time dropped from **1500.4 ms → 1121–1179 ms**. On 6-layer cold sweeps without `HostCache` (layers 4–9, 44.81 GB, two repeats), updated code ran in **15.09 s / 14.02 s** vs **16.23 s / 16.22 s** for `4ce06d8` (**1.08×–1.16×**).
- **Parity**: After two full 40-layer steps, finite outputs matched `4ce06d8` with video cosine **0.9999996** (`rel_l2 = 0.00093`, `max_abs = 0.0051`) and audio cosine **0.9999993** (`rel_l2 = 0.00119`, `max_abs = 0.0072`), and matched `0a2481d` with video cosine **0.9999996** and audio cosine **0.9999981**. Sub-op deterministic checks on Layer 4 confirmed bitwise equality for `mHC` pre-mixing and un-chunked `split_linear`, sub-ULP parity (`rel_l2 ≤ 1e-5`) for fused `rms_norm` and `mHC` post-update, and standard BF16 1-ULP difference (`rel_l2 = 0.0028`) between cuDNN SDPA and FlashAttention-2.
- **Rejected ideas**: Zero-copy `POSIX_FADV_WILLNEED` / `readahead(2)` warming (slower than `f.readinto`, `12.17 s` vs `11.13 s` full RAM and `17.36 s` vs `13.41 s` modest RAM, because Linux caps each call to `io_pages` and returns asynchronously before DMA completes), enlarging `token_chunk` for non-expert blocks (hurt L2 locality: `592.5 ms` at 512 vs `609.2 ms` at 4096), and pausing `ShardWarmer` during `BankReader` (`12.85 s` vs `11.89 s`). Note also that this container's Triton 3.3.0 nightly failed `tl.dot` on `sm_120`, so both baselines and candidate automatically fell back to PyTorch `_portable` grouped matmul while the new elementwise/reduction Triton kernels compiled cleanly.

**Repeatability.** With deterministic PyTorch operations enabled, every layer returned bit-for-bit identical values for synchronous transfers, pinned staging alone and pinned staging with eight file readers. With ordinary CUDA settings, even two passes with the same code and no file readers diverged by 0.130 relative L2 distance over six layers. A fixed seed alone does not guarantee identical frames across runs.

## Audio export check

For [ten INT8 ConvRot renders](tests/results/int8-audio-export.json), we saved the stereo waveform from ComfyUI before video export and compared it with the AAC track decoded from each published MP4. All ten aligned at zero sample offset. No samples exceeded full scale. The waveform correlation ranged from 0.99871 to 0.99956. Export changed the RMS level by less than 0.04 dB in every clip.

If a clip sounds quiet or artificial, listen to the decoder output before changing export settings. These measurements cover the export stage only. The clips use different prompts, so they cannot isolate the effect of transformer quantization on sound quality.
