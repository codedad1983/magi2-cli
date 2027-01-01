# Atomic MAGI-2 benchmarks

[RTX 5090 · two engines](#rtx-5090--four-clips) · [RTX 5090 · single clips](#rtx-5090--one-clip) · [12 GB RTX 5070](rtx-5070-q3/) · [Earlier runs](previous-runs/) · [CUDA probes](rtx-5090-probes/)

## RTX 5090 · four clips

**4.83× faster sampling** on identical Q3 weights. Both runs used four prompts with matching embeddings, noise and sampling settings, 16 steps, no LoRA. Each MP4 contains 5.2 seconds at 640 × 352, 12.5 fps with stereo audio. One measured pair on a 32 GB RTX 5090, Ryzen 9 9950X, 178.8 GiB RAM limit, PCIe 5.0 ×16 and NVMe.

| Engine | Sampler | Through four MP4s | Peak GPU | Peak RSS | Cost per clip |
|---|---:|---:|---:|---:|---:|
| [MAGI-2-ComfyUI 1c3e9d2](https://github.com/alisson-anjos/MAGI-2-ComfyUI/tree/1c3e9d2c3246bc332a4f85fb1e9d73ad475780c8) | 31m 12s | 31m 26s summed | 18.93 GiB | 150.17 GiB | USD 0.190 |
| [Atomic Native INT8 MoE](rtx-5090-q3/atomic-api.json) | **6m 27s** | **6m 44s continuous** | 26.72 GiB | 155.47 GiB | USD 0.041 |

We timed both samplers directly. Upstream used its per-expert Q3 fallback. Its total adds separate stage measurements. Atomic used more memory and a different arithmetic path. The output videos differ.

[Watch four pairs](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.1.0/Atomic-MAGI-2-Q3-comparison.mp4) · [Interactive ZIP](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.1.0/Atomic-MAGI-2-viewer.zip) · [Protocol and similarity](rtx-5090-q3/) · [16 steps](rtx-5090-q3/steps.csv) · [Telemetry](rtx-5090-q3/#measurement-files)

## RTX 5090 · one clip

[![MAGI-2 on the same RTX 5090 with Q2 E8P, Q3 W3A8 and Q4 W4A8, seed 45.](../docs/single-clip-comparison.jpg)](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.1.0/MAGI-2-RTX-5090-Q2-Q3-Q4.mp4)

[Watch Q2, Q3 and Q4](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.1.0/MAGI-2-RTX-5090-Q2-Q3-Q4.mp4) · [Download the interactive viewer](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.1.0/MAGI-2-RTX-5090-Q2-Q3-Q4-viewer.zip) · [SHA-256](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.1.0/MAGI-2-RTX-5090-Q2-Q3-Q4-SHA256SUMS.txt)

Same physical machine, single yellow Labrador prompt, seed 45. Each row measures the complete ComfyUI graph once. A single clip has a different latency from the per-clip average of a batch.

| Atomic checkpoint | Sampler | Through MP4 | Peak GPU | Graph cost | Files |
|---|---:|---:|---:|---:|---|
| [Q2 · QuIP# E8P](rtx-5090-single/) | 153.04 s | **2m 43s** | 22.33 GiB | USD 0.066 | [MP4](https://raw.githubusercontent.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/main/benchmarks/rtx-5090-single/q2/labrador.mp4) · [Graph](rtx-5090-single/q2/workflow.json) |
| [Q3 · W3A8](rtx-5090-single/) | 157.64 s | **2m 49s** | 22.75 GiB | USD 0.068 | [MP4](https://raw.githubusercontent.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/main/benchmarks/rtx-5090-single/q3/labrador.mp4) · [Graph](rtx-5090-single/q3/workflow.json) |
| [Q4 · W4A8](rtx-5090-single/) | 227.87 s | **3m 58s** | 22.65 GiB | USD 0.096 | [MP4](https://raw.githubusercontent.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/main/benchmarks/rtx-5090-single/q4/labrador.mp4) · [Graph](rtx-5090-single/q4/workflow.json) |

[Compare video and sound](rtx-5090-single/#video-and-evidence) · [Step timings, memory, disk traffic and checksums](rtx-5090-single/) · [CSV](rtx-5090-single/comparison.csv)

Costs in these two tables use the rental rate of USD 1.4522 per hour, with weights staged. Batch costs divide total stage or graph time by four. They exclude installation, downloads, idle time and traffic charges.

## RTX 5090 · frame quality

[**Open the quality report**](rtx-5090-quality/) · [Download the interactive comparison](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.1.0/MAGI-2-RTX-5090-quality.html) · [195 frames CSV](rtx-5090-quality/frames.csv)

The same three MP4s were evaluated at two sizes. Q3 used 60.25 GB less storage and finished 68.57 s earlier than Q4 on this prompt. Their mean MUSIQ gap depends on the evaluation size. Q2 showed the least movement and highest consistency. These measures describe one seed.

| Mean per clip | Q2 | Q3 | Q4 |
|---|---:|---:|---:|
| MUSIQ · original 640 × 352 | 56.41 | 63.36 | 63.60 |
| MUSIQ · 512 × 281 | 53.90 | 59.51 | 61.58 |
| Aesthetic prediction | 6.94 | 6.93 | 7.07 |
| Subject consistency | 0.9249 | 0.8874 | 0.9180 |

## Verify the numbers

From a local clone, run `python3 benchmarks/verify.py` with Python 3.9 or later. This checks stored timings, noise and conditioning hashes, memory peaks, per-clip cost, MP4 checksums, probe manifests, per-frame measurements and score averages. It needs no GPU. [Verification source](verify.py).

## Other measurements

- [Earlier Q3, Q4 and Q2 on RTX 5090](previous-runs/) used different hosts, Triton implementations and schedules.
- [CUDA profiles and microbenchmarks](rtx-5090-probes/) cover 29 later probes, 13 isolated expert kernels and the original two-step Triton control.
- [RTX 5070 with 12 GB](rtx-5070-q3/) produced a single Q3 MP4 in 11m 23s, with 7.80 GiB observed peak VRAM.

[Install](../README.md#install) · [Weights](../README.md#weights) · [License](../LICENSE) · [Notice](../NOTICE)
