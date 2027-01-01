# mHC Cache for MAGI-2

mHC Cache is an experimental EntroPack speed mode introduced in [0.2.11](https://github.com/alisson-anjos/MAGI-2-ComfyUI/commit/9ee399168f6ca5f6255ea7204f01510cd13c30db). It reduces the number of times MAGI-2 loads and runs the middle 38 layers. Choose Exact when small moving details are important.

## Try it in ComfyUI

Download the [720p UniPC2 workflow](https://github.com/alisson-anjos/MAGI-2-ComfyUI/raw/main/examples/t2v_entropack_720p_unipc_mhc.json) or the [API JSON](https://github.com/alisson-anjos/MAGI-2-ComfyUI/raw/main/examples/t2v_entropack_720p_unipc_mhc_api.json). The workflow uses automatic memory settings. The measurements below use fixed cache budgets.

1. Load an EntroPack model and use a single prompt with batch size 1.
2. In **MAGI-2 · Sampler**, choose **mHC Cache (EntroPack, experimental)** under `speed_mode`.
3. Select `unipc2_bh2_logsnr` (used in the workflow), `unipc2_bh2_shifted` or `euler`. LogSNR can cause ghosting with fewer than 8 steps. Keep `magi2_shifted`, video shift 7 and audio shift 3. Use at least 8 steps.
4. Turn off Grow and Long Video. Disconnect LoRAs, custom SAMPLER and SIGMAS inputs.
5. Render a second clip with Exact. Keep the same seed, prompt, sampler and memory settings. Compare motion, fine textures and audio.

> **Memory:** the cache keeps a copy of the video's state on the card. At 1280×720 and 5 s that is about 2.6 GB at 12.5 fps and 5.3 GB at 25 fps, on top of what the video needs. When it does not fit, the node turns the cache off, says so in the console and makes the video in Exact mode. Versions before 0.2.17 went on and could fill the card and the RAM.

## How it works

The inspiration was [LiteCa by Mian-Heng Shan et al.](https://arxiv.org/abs/2612.06318) and the [Tela implementation for MiniMax-H3](https://github.com/sfumato-ai/tela/blob/main/native/src/models/h3/dit_liteca.cpp). MAGI-2 uses manifold-constrained hyper-connections (mHC). This implementation uses those stream-mixing matrices to build its own approximation.

Each branch mixes the incoming streams and adds a contribution from attention or the feed-forward network. During a full pass, the cache composes the mixing matrices into one matrix per token and records the aggregate contribution. For input X and output Y of the middle layers, it stores M and B = Y − MX. On the next selected step it estimates the new output as MX′ + B, using the new first-layer result X′. The final layer still runs normally. Both the mixing and the added features are frozen for that one reuse step.

The first four and last three steps run in full. At 8 steps only step 5 reuses the previous pass. At 16 steps the reuse steps are 5, 7, 9, 11 and 13. Missing history forces a full pass. Budget about 47 MiB per 1,000 padded tokens for the additional state.

## Experiments

All runs used an RTX 5090, EntroPack 1.7b, seed 42, 25 frames at 12.5 fps, top-k 8, default attention, no LoRA, no Grow and no Refiner. Each row represents one run per mode. Timings cover sampling only. Read counts come from Linux `/proc/self/io` in decimal GB. They depend on memory residency, storage and prefetch.

| Sampler | Resolution | RAM / VRAM cache (GiB) | Exact → mHC time | Exact → mHC reads | Reduction in reads |
| --- | --- | --- | --- | --- | --- |
| Euler 16 | 448×256 | 34 / 12 | 405.0 → 472.8 s | 1064.4 → 748.6 GB | 29.7% |
| Euler 16 | 1280×720 | 34 / 6 | 725.0 → 340.9 s | 1419.9 → 983.4 GB | 30.7% |
| Euler 8 | 1280×720 | 18 / 6 | 204.0 → 184.2 s | 722.4 → 635.3 GB | 12.1% |
| UniPC2 BH2 + LogSNR 8 | 1280×720 | 18 / 6 | 211.3 → 184.7 s | 722.5 → 635.3 GB | 12.1% |

Other GPU workloads affected both 16-step Euler comparisons. Their total times cannot establish a speedup. The smaller resolution was a smoke test. Use 720p or higher for EntroPack 1.7b. Both 8-step pairs used the updated EntroPack reader. Euler saved 19.8 s (9.7%). UniPC2 saved 26.6 seconds (12.6%) while peak VRAM rose from 15.18 to 16.34 GiB.

### Prompt

> A red fox walks across fresh snow beside a quiet pine forest at sunrise. Low golden sunlight illuminates the fur and falling snowflakes. Soft footsteps crunch in the snow and a light wind blows.

### What changed visually

With Euler at 8 steps, the paws showed motion blur in both modes. We saw little difference in the paw outlines between Exact and cache in the sampled frames. This single scene does not establish a general advantage for either sampler.

In the UniPC2 comparison, the fox's gait and the position of trees changed slightly. The paws looked softer in some frames. A viewer also reported missing foreground snowflakes. Because the framing and motion differed, the comparison cannot establish that the cache caused additional motion blur or removed specific flakes. Watch the full clips and compare matching areas at native resolution. Fine particles, fur and fast movement deserve particular attention.

### Moving reuse from step 5 to step 4

We ran a separate experiment with the same UniPC2 settings, changing only the reuse step. Reusing step 4 took 183.2 s and read 635.3 GB. Some paw outlines looked clearer, but the improvement was inconsistent and some snow texture looked softer. The released eight-step mode still reuses step 5.

We also checked all 25 decoded frames. Each number below is the mean absolute value of a 3×3 discrete Laplacian (OpenCV default kernel, float32 grayscale, 0–255) inside a fixed crop. Pixel bounds are listed as x and y ranges, excluding the upper endpoint.

| Crop | Exact | Reuse step 5 | Reuse step 4 |
| --- | ---: | ---: | ---: |
| Paw area (240–840, 440–610) | 4.29 | 4.29 | 4.32 |
| Foreground snow (30–1250, 595–715) | 2.91 | 2.89 | 2.79 |
| Body area (350–720, 230–435) | 4.05 | 3.96 | 4.01 |

This measures local contrast. Changes in framing, compression and movement affect it. It cannot count snowflakes or distinguish motion blur from a different pose. For scenes where foreground particles matter, use Exact as the reference.

## References

- [LiteCa research code](https://github.com/samynhn/LiteCa)
- [MAGI-2 HyperConnection and TransformerLayer](https://github.com/alisson-anjos/MAGI-2-ComfyUI/blob/main/backend/native/transformer.py)
- [Cache implementation](https://github.com/alisson-anjos/MAGI-2-ComfyUI/blob/main/backend/mhc_cache.py) and [EntroPack integration](https://github.com/alisson-anjos/MAGI-2-ComfyUI/blob/main/backend/entropack_ops.py)
- [Tests for layer loads, progress and missing history](https://github.com/alisson-anjos/MAGI-2-ComfyUI/blob/main/tests/test_mhc_cache.py)
