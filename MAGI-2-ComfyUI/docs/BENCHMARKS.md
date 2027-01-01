# Benchmarks

[Back to the README](../README.md)

## Memory presets

| GPU VRAM | `vram_cache_gb` | `experts_per_batch` | `token_chunk` | `tile_size` | `ram_cache_gb` | Recommended |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| **8–12 GB** | `0` | `16` | `512` | `256` | `RAM - 16` | `640×352` |
| **16 GB** | `0` | `64` | `512` | `512` | `RAM - 16` | `640×352` / `896×512` |
| **24 GB** | `14` | `64` | `1024` | `512` | `RAM - 16` | `640×352` / `896×512` (`2` MoE layers in VRAM, peak `21.50 GiB`) |
| **32 GB** | `21` | `128` | `1024` | `0` | `RAM - 16` | `640×352` / `896×512` / `1280×720` (`3` MoE layers in VRAM, peak `28.33 GiB`) |

These presets were measured with W4A8 at `640×352`. Leave a few GiB of VRAM free: a full card can spill into system RAM and slow down a lot. For longer, larger or 25 fps videos, lower `vram_cache_gb`.

**Measured with QTIP 2-bit on an RTX 5090 (32 GB) with 80 GB RAM available, 16 steps, `Off (Exact)`, `Default` attention:**

| Video | `vram_cache_gb` / `ram_cache_gb` | Warm step | Denoising |
| --- | ---: | ---: | ---: |
| `640×352`, 12.5 fps, 5 s | `20` / `46` | `~27 s` | `9.1 min` (three slow steps included) |
| `640×352`, 25 fps, 5 s | `15` / `46` | `~36 s` | `10.0 min` |
| `640×352`, 25 fps, 8 s | `15` / `52` | `~48 s` | `14.0 min` |
| `896×512`, 25 fps, 5 s | `7` / `52` | `~63 s` | `17.4 min` |

### Single Images and Clips up to 30 s

- **Single image:** set `seconds` to `0` in `MAGI-2 · Sampler`, then connect the decoded images to `Save Image`. Sizes up to `2048×2048` look good. At 4K the scene repeats side by side.
- **Long clips:** `seconds` goes up to `30`. Write the prompt as timed shots, for example `Shot 1, 0 to 4 seconds: ...`. The longest tested clip at `1280×720` is 20 s, see [Your PC](YOUR_PC.md).

Measured with QTIP 2-bit on an RTX 5090 (32 GB) with 80 GB RAM, 16 steps, `Off (Exact)`, `SageAttention`, `ram_cache_gb=44`:

| Output | `vram_cache_gb` | Step | Total time |
| --- | ---: | ---: | ---: |
| 4 images, `1280×720` | `8` | `~34 s` | `10.0 min` (`2.5` each) |
| 4 images, `1920×1088` | `6` | `~46 s` | `13.2 min` (`3.3` each) |
| 2 images, `2048×2048` | `4` | `~45 s` | `12.7 min` (`6.4` each) |
| `640×352`, 12.5 fps, 15 s | `8` | `~41 s` | `11.7 min` |
| `640×352`, 25 fps, 15 s | `3` | `~70 s` | `19.2 min` |
| `896×512`, 12.5 fps, 15 s | `3` | `~72 s` | `19.6 min` |
| `448×256`, 12.5 fps, 30 s | `8` | `~42 s` | `11.8 min` |
| `640×352`, 12.5 fps, 30 s | `3` | `~70 s` | `19.5 min` |

## EntroPack and QTIP on the same scenes

Two models of the same size (128 GiB) on the same machine, with the RAM that a home PC has left for the model. RTX 5090, 896×512, 65 frames at 12.5 fps (30,849 tokens), 8 steps, v3 LoRA, exact attention, `keep_in_ram` on, no refiner, SSD 4.8 GB/s.

| PC | `ram_gb` | Model | First video | Second video | Step | Peak RAM | SSD read, second video | Energy |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 GB | 87 | QTIP 2-bit | 214 s | **172 s** | **18.9 s** | 102 GB | 266 GB | ~21 Wh |
| 128 GB | 87 | EntroPack mix | 235 s | 201 s | 23.1 s | 101 GB | 230 GB | ~28 Wh |
| 96 GB | 63 | QTIP 2-bit | 203 s | **177 s** | **19.6 s** | 78 GB | 462 GB | ~21 Wh |
| 96 GB | 63 | EntroPack mix | 226 s | 203 s | 23.3 s | 78 GB | 436 GB | ~28 Wh |
| 64 GB | 33 | QTIP 2-bit | 213 s | **194 s** | **21.9 s** | 43 GB | 714 GB | ~21 Wh |
| 64 GB | 33 | EntroPack mix | 221 s | 205 s | 23.6 s | 50 GB | 694 GB | ~28 Wh |

"Step" is the mean of steps 2 to 8 of the second video. The first and the second video are different scenes, one run each. The EntroPack mix uses 2.3 bits in layers 2–7 and 32–37 and 2 bits in layers 8–31. It is a test build and not one of the downloads.

- **QTIP is faster:** about 15% per video with 128 and 96 GB of RAM, 5% with 64 GB.
- **EntroPack loses almost nothing with less RAM:** 23.1 s per step with 87 GB for the model, 23.6 s with 33 GB. With the whole model in RAM it took 22.9 s.
- **The SSD matters.** With 64 GB of RAM, EntroPack reads 79 GB in every step, about 3.4 GB/s without a pause. On a slower SSD the steps take longer.
- **The PCs are simulated.** The machine had more RAM, and `ram_gb` limited what the model used. The reads bypass the page cache of the system, so the spare RAM did not help.

**Picture**, judged by eye from three still frames per video: EntroPack was better than QTIP in three scenes (cyclist, face, neon sign) and equal in one (hands on a guitar). In the face scene the difference is small. QTIP wrote the text of the sign twice. Four videos are too few for a final verdict.

Side by side, with these numbers below the picture: [neon sign (128 GB)](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/compare_qtip2bit_entropack128_sign.mp4) · [face (128 GB)](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/compare_qtip2bit_entropack128_face.mp4) · [neon sign (actual 64 GB PC)](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/compare_pc64_ep128_vs_qtip_sign.mp4) · [face (actual 64 GB PC)](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/compare_pc64_ep128_vs_qtip_face.mp4)

### Two seeds in one pass on an RTX 4090

[Open the ComfyUI workflow](../examples/t2v_entropack_batch2.json) or use the [API example](../examples/t2v_entropack_batch2_api.json). Both use automatic cache settings by default. Select the installed EntroPack 2b checkpoint. The measurements below used the DMD2 g0042 LoRA, which is bypassed in the workflow now. Keep both Save Video nodes enabled. The two Decode nodes select clips 0 and 1 from one sampler output.

We measured the unified EntroPack 2b model on a Linux RTX 4090 with 44 GiB of RAM cache and 6 GiB of VRAM cache. The process used about 55–56 GiB of host RAM. Each run started a new process and generated a 640×352 rally scene at 12.5 fps, 41 frames, four Euler steps, Exact mode, default attention and top-k 8. The individual runs used seed 42. The batch added seed 43.

| Reader and batch | Direct reads, total | Sampler, total | Sampler per clip | Peak allocated VRAM |
|---|---:|---:|---:|---:|
| Original (`2d4ca0d`), one clip | 360.19 GB | 118.06 s | 118.06 s | 11.68 GiB |
| Original, repeat | 360.19 GB | 116.64 s | 116.64 s | 11.68 GiB |
| Stop prefetch at the final step, one clip | 359.78 GB | 115.10 s | 115.10 s | 11.68 GiB |
| Same change, two clips | 359.78 GB | 131.56 s | 65.78 s | 12.27 GiB |

**Batching halved checkpoint reads per clip** to 179.89 GB and reduced sampler time per clip by 42.8% compared with the modified single-clip run. The two clips took longer together than one clip alone. The sampler times exclude text encoding, decoding and MP4 export.

Stopping speculative reads at the end saved 404 MB across the entire individual run. Steps 2–4 averaged 20.90 s with the change and 21.33 s and 20.87 s in the two original runs. These measurements do not establish a steady-state speedup. All runs used 12 readers. Direct read totals include alignment and prefetch for the checkpoint only.

All five MP4s decoded with 41 frames and stereo audio. Even the two original runs differed at the pixel level with the same seed. This test checks generation and resource use. It does not establish visual equivalence.

### EntroPack on RTX 3090 / 4090 / 5090 (`74b43f5`)

Measured with DMD2 v3 LoRA (`6–8` steps, `12.5 fps`, `keep_in_ram=True`). Starting with **`74b43f5`**, Linux slab reads use **`O_DIRECT` + `backend/slab_plan.py`** directly into pinned memory (zero OS page cache, no VRAM/RAM duplication, cold Step 1 cut from `172–212 s` down to `38–63 s`). Since `b607833`, Windows reads directly from the SSD too. That reader was tested on Windows alone, not yet with a whole video.

**Real `64 GB` / `96 GB` PC simulation (`O_DIRECT`, zero page cache, `NVMe 4.2 GB/s`, `entropack_2b_unified`, RTX 4090, `896×512 × 5s`, `8 steps`, `Grow "3 sizes"`, `Spark 20%`):**

| Real PC Target | `ram / vram` | Disk Read / Step | Peak RAM | Peak VRAM | Cold Step 1 | `672×384` (st 2–6) | `896×512` (st 7–8) | 8-step Video |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **96 GB PC** | `76G / 8G` | **`37 GB`** | **`87.2 GiB`** | **`16.72 GiB`** | **`41.9 s`** | **`16.3–17.0 s`** | **`24.9–25.1 s`** | **`2.96 min`** |
| **64 GB PC** | `44G / 8G` | **`69 GB`** | **`55.2 GiB`** | **`16.72 GiB`** | **`38.2 s`** | **`23.5–23.9 s`** | **`28.9 s`** | **`3.62 min`** |

**Cross-GPU EntroPack & QTIP-1.5-Mix comparisons (same 3 prompts, `seed=42`):**

| GPU | Model | Size / Length | Attention / Mode | Cold Step 1 | Warm step | `keep_in_ram` Step 1 | Peak VRAM | RAM RSS |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| **RTX 3090 (24G)** | `1.7b_unified` | `640×352`, 4 s (6 st) | `Default` (`ram=116G`, `vram=4G`) | `274.7 s` | **`23.3–23.5 s`** | **`22.8 s`** (`0 SSD`) | `12.85–13.35 GiB` | `115.1 GiB` |
| **RTX 3090 (24G)** | `qtip_15_mix` | `640×352`, 4 s (6 st) | `Default` (`ram=116G`, `vram=4G`) | `163.8 s` | `26.9–29.1 s` | `50–55 s` | **`8.85 GiB`** | **`99.5–100.7 GiB`** |
| **RTX 3090 (24G)** | `qtip_15_mix` | `896×512 → 1920×1088` (8 st + Ref.) | `Grow Off`, `Spark 20–30%` (`ram=108G/vram=4G`, `326 MB/s`) | `217.1 s` | `40.7–41.9 s` (`6.0 m`/vid) | `71.3 s` | **`11.33 GiB`** (`10.09` ref.) | `101.7–111.3 GiB` |
| **RTX 4090 (24G)** | `2b_unified` | `640×352`, 4 s (6 st) | `Default` (`e818b27`, static-pin) | `212.1 s` | **`17.17–18.08 s`** (`13.5×` vs LRU) | **`17.5 s`** (`0 SSD`) | **`10.25–10.74 GiB`** | `119.9 GiB` |
| **RTX 4090 (24G)** | `2b_unified` | `1280×720`, 5 s (6 st) | `Spark 30%` (`Kitchen` w., `vram=0G`) | `220.4 s` | **`53.0–53.4 s`** | `57.0 s` (`0 SSD`) | **`14.05–14.59 GiB`** | `121.0 GiB` |
| **RTX 4090 (24G)** | `2b_unified` | `896×512 → 1920×1088` (8 st + Ref.) | `Grow 3` + `Wan2.2_VAE` (`ram=76G/vram=8G`, `96G PC`) | `40.9 s` | **`16.3–25.4 s`** (`2.6–3.1 m`) | **`15.5 s`** | **`16.72–17.23 GiB`** (`10.60` ref.) | **`89.8–92.7 GiB`** |
| **RTX 5090 (32G)** | `2.3b_unified` | `896×512 → 1920×1088` (8 st + Ref.) | `Grow Off`, `Spark 20–30%` (`ram=155G/vram=8G`) | `125.9 s` | **`18.6–18.8 s`** (`2.53 m`/vid) | **`19.5 s`** (`0 SSD`) | **`16.73–16.74 GiB`** (`10.09` ref.) | `155.9 GiB` |
| **RTX 5090 (32G)** | `2.3b_unified` | `1280×720`, 10 s (6 st) | `Spark 30%` (`Kitchen` w., `vram=0G`) | `414.3 s` | **`67.0 s`** (`1.91×` vs `128.4 s`) | `81.1 s` w. / `66.9 s` | **`23.48 GiB`** | `142.5 GiB` |
| **RTX 5090 (32G)** | `2.3b_unified` | `1280×720`, 30 s (`chain3x10`) | `Spark 30%` (`Kitchen` w., `vram=0G`) | `12.76 m` c1 | **`7.18 m`/chunk** (c2/c3) | **`28.61 m` total** | **`23.48 GiB`** | `144.7 GiB` |

Key fixes & discoveries:
- **`O_DIRECT` + `slab_plan.py` (`74b43f5`):** eliminates Linux OS page-cache doubling, prevents VRAM/RAM cache duplication, and spreads disk reads evenly — **`896×512 5s` runs in `3.62 min` inside `55.2 GiB` RAM** on a normal `4.2 GB/s` NVMe SSD!
- **Static-pin RAM cache (`e818b27`):** cyclic LRU evicted Layer 2 right before the next step whenever `model > ram_cache` (`231.9 s/step` on RTX 4090 `2b`). Static pinning cut steps to **`17.17–18.08 s/step` (`13.5×`)**.
- **`Grow` requires `Wan2.2_VAE.pth`:** without it, latent bicubic resizing causes double-exposure ghosting (amplified by the Refiner). With `Wan2.2_VAE.pth`, ghosting is completely eliminated (`+6.8 s` resize, **`3.08 min`** total on a `96 GB` PC).
- **Audio tip:** quoted dialogue + `8 steps` raised `dialogue_cafe` speech volume from `-31.8 / -15.2 dB` (ambient only) to **`-20.9 / -3.0 dB`** (clear spoken English!).

### Refiner (`896×512, 65f @ 12.5 fps → 1920×1088, 130f @ 25 fps`, 269,280 tokens, `tile_size=512`)

| GPU | Refiner | Decode | Loading | Peak VRAM | Host RAM |
| --- | ---: | ---: | ---: | ---: | ---: |
| **RTX 5090 (32G)** | **`33.3 s`** | **`34.8–34.9 s`** | `27.0 s` | **`10.09 GiB`** | `26.3 GiB` |
| **RTX 4090 (24G)** | **`42.8–42.9 s`** | **`37.2–37.4 s`** | `23.6 s` | `10.60 GiB` | `25.2 GiB` |
| **RTX 3090 (24G)** | `90.7–91.1 s` | `64.2–64.4 s` | `20.2 s` | **`10.09 GiB`** | `25.3 GiB` |

Side-by-side comparison videos (metric cards below each clip):
- **3-way `1088p` (`3090 QTIP-1.5` vs `4090 EP 2b 96G PC Grow+WanVAE` vs `5090 EP 2.3b`):** [dialogue cafe](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/compare_3way_refined_3090_4090_5090_dialogue_cafe.mp4) · [action rally](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/compare_3way_refined_3090_4090_5090_action_rally.mp4)
- **Base vs Refiner (`1088p`):** [4090 96G PC Grow+WanVAE (dialogue)](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/compare_4090_2b_96gPC_grow_wanvae_base_vs_refined_dialogue_cafe.mp4) · [3090 QTIP-1.5-Mix (action, 11.3G VRAM)](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/compare_3090_qtip15mix_base_vs_refined_action_rally.mp4)

### Grow Pixel-Path Overhead (`small_start.enlarge_picture` + `Wan2.2_VAE.pth`, RTX 3090 24 GB)

| Output Size / Frames | `50% → 100%` | `75% → 100%` |
| --- | ---: | ---: |
| `896×512`, 65 frames | **`14.69 s`** / `3.47 GiB` | **`15.26 s`** / `4.26 GiB` |
| `1280×720`, 125 frames | `33.88 s` / `6.26 GiB` | `47.97 s` / `7.44 GiB` |
| `1280×720`, 250 frames | `64.16 s` / `7.56 GiB` | `92.23 s` / `7.82 GiB` |

On an RTX 4090 (`96 GB PC`, `896×512 65f`, `8 steps`), `enlarge_picture` takes **`6.4–6.8 s`** (~`3.7%–4.1%` of `156.6–184.9 s` sampling). At `1280×720` (`125–250f`), the pixel path grows to **`34–92 s`** and **`6.3–7.8 GiB`** peak VRAM.

## Verified Benchmarks (`640×352 @ 12.5 fps`, `5.0s` → `65 frames / 5.20s`, `top_k=8`)

| Profile / Run | Time | Peak VRAM | Host RAM (RSS / Peak) | Notes |
| --- | ---: | ---: | ---: | --- |
| **`Qwen3.5-27B` W4A8 Text Encoder** | `5.0–14.0s` | **`0.90 GiB`** | `14.65 / 14.69 GiB` | Down from `49.30 GiB` BF16 (**54.7× less**), `cos = 0.9717` |
| **16 GB Zero-Cache (`vram=0G, ram=0G`)** | **`87.8s`/step** | **`7.86 GiB`** | **`5.61 / 14.69 GiB`** | Down from `200.8s` `mmap` (**`2.29×` faster**); tiled decode `1.44 GiB` |
| **16 GB Zero-Cache (`batch=4`, layer-shared)** | **`92.1s` total (`23.0s`/clip)** | **`7.86 GiB`** | `11.68 / 14.89 GiB` | **`3.83×`/clip** vs `batch=1` (`88.2s`), **`0.00 GiB` extra VRAM**, `v_cos=0.999590`, `a_cos=0.999123` |
| **24 GB Balanced (`vram=14G, ram=0G`)** | **`88.3s`/step** | **`21.50 GiB`** | `5.83 / 14.69 GiB` | `2` MoE layers resident in VRAM; decode `2.83 GiB` |
| **32 GB + 64 GB RAM (`vram=21G, ram=48G`)** | `87.8s` Step 1 · **`68.7s`/step** warm | **`28.33 GiB`** | `50.38 / 50.46 GiB` | `3` MoE layers in VRAM + `6` in RAM |
| **32 GB Fast (`vram=21G, ram=95G`, Exact)** | `87.8s` Step 1 · **`55.1–56.3s`/step** warm | **`28.33 GiB`** | `101.64 / 102.22 GiB` | `3` MoE layers in VRAM + `13` in RAM; decode `3.48 GiB` |
| **32 GB Fast — Full 16-Step (`cache_mode="Fast (1.5x)"`)** | **`11.5 min` (`688.7s`)** | **`28.33 GiB`** | `100.43 / 105.96 GiB` | **Denoising `11.1 min`** (`2.5×` faster vs `29.0 min` `mmap`); 5 skipped steps at `2.4–2.5s`, `audio_env_corr=0.9961`, visually sharp |
| **32 GB Fast — 10-Video Batch (`batch=10`, `Turbo (1.9x)`)** | **`48.5 min` (`4.8 min`/video)** | **`27.65 GiB`** | `88.77 / 106.93 GiB` | `vram=21G, ram=70G`; 5 skipped steps at `19.4–20.2s` (`1.9–2.0s`/clip); spoken English voice + SFX on all 10 clips ([samples](../SAMPLES.md)) |
| **96 GB Cached (`vram=78G, ram=90G`, `Turbo (1.9x)`)** | **`8.1 min`** denoise (`499.6s` total) | `82.89 GiB` | — | **`28.20 dB PSNR`, `0.8729 SSIM`, `0.9838` audio corr** (beats `Euler-10` `25.57 dB` / `0.8192 SSIM` for the same 10 SSD reads!) |
| **96 GB Cached (`vram=78G, ram=90G`, `Euler-10`)** | **`7.6 min`** denoise (`466.2s` total) | `82.89 GiB` | — | `25.57 dB PSNR`, `0.8192 SSIM`, `0.9907` audio corr |
| **96 GB Cached (`vram=78G, ram=90G`, Exact 16-Step)** | **`13.1 min`** denoise | `82.89 GiB` | `100.21 / 110.75 GiB` | `11` VRAM / `12` RAM; `92.1s` Step 1 · `44.3–46.2s`/step Steps 2–16 |
| **Tiled Decode (`tile_size=256`) + Stereo Audio** | `~10s` | **`1.44 GiB`** | `6.40 GiB` | Full-frame decode: `3.48–3.96 GiB`; frame-synced `44.1 kHz` stereo |

> **Batch `O_DIRECT` v2 + cross-layer head-0 prefetch:** 12 threads with 1 unified barrier per MoE head and CUDA Event ping-pong sync lifts measured streaming throughput from **`4.04 GiB/s` (`1,689 ms/layer`) → `5.10 GiB/s` (`1,337 ms` per 6.82 GiB MoE layer)**, bit-exact (`torch.equal=True`).
>
> **GPU Triton grouped MoE compute:** **`133.0 ms/layer`** (`8.31 ms/head`) on the full `17,079`-token sequence (**`18.72×`** faster than per-expert calls; bit-exact unpack `max_diff = 0.000000`).

## Experimental mHC cache for EntroPack

In **MAGI-2 · Sampler**, select **mHC Cache (EntroPack, experimental)** under
`speed_mode`. Use one clip, at least 8 steps, Euler or UniPC2 BH2, `magi2_shifted`, default
shifts (7 and 3), Grow off and no LoRA, custom sigmas or Long Video.

Inspired by [LiteCa](https://arxiv.org/abs/2612.06318), this MAGI-2 experiment
uses the model’s manifold-constrained hyper-connections (mHC). On a capture step it composes the middle
layers' mixing matrices and stores their combined additive contribution.
On the next step it applies that cached transform to the current first-layer
output and runs the final layer normally. This costs about 47 MiB of extra
VRAM per 1,000 padded tokens. A missing capture forces a full pass.

For 16 steps the cache is used on steps 5, 7, 9, 11 and 13. A synthetic
40-layer test counted 450 layer loads versus 640 for Exact. Physical SSD
reads and generation time depend on prefetch, memory residency and routing.

### UniPC2 BH2 + LogSNR with 8 steps

One paired run on an RTX 5090 using EntroPack 1.7b, 1280×720, 25 frames,
12.5 fps, seed 42, 18 GiB of RAM cache and 6 GiB of VRAM cache.
The scene shows a fox walking in snow. Step 5 reused the 38 middle layers.

| Mode | Sampling time | Process reads | Peak VRAM |
| --- | ---: | ---: | ---: |
| Exact | 211.3 s | 722.5 GB | 15.18 GiB |
| mHC Cache | 184.7 s | 635.3 GB | 16.34 GiB |

Sampling took 12.6% less time and Linux `/proc/self/io` reported 12.1%
fewer bytes read. Timings exclude prompt encoding and decoding. See the
[mHC Cache experiments](MHC_CACHE.md) for reproduction settings, the Euler
runs and observations on motion, fur and foreground snowflakes.
