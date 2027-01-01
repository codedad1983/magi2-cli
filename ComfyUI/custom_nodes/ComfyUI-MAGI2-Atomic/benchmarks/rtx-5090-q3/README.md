# MAGI-2 482B · Q3 on one RTX 5090

**4.83× faster sampling, 79.3% less sampler time.** One pair of runs on the same host, four prompts per run. Atomic ran first, followed by upstream. The checkpoint, input embeddings, noise and sampling schedule matched.

[Timings](steps.csv) · [Metrics](metrics.json) · [Prompts](sfw_batch.txt) · [Atomic graph](atomic-api.json) · [Upstream settings](alisson-equivalent-settings.json) · [Video pairs](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.1.0/Atomic-MAGI-2-Q3-comparison.mp4)

## Time for four clips

| Stage | MAGI-2-ComfyUI | Atomic |
|---|---:|---:|
| Text encoding | 6.77 s | 9.05 s |
| Sampler including initialization | 1,871.66 s | 387.34 s |
| First step | 131.30 s | 36.61 s |
| Median of steps 2–16 | 115.70 s | 22.98 s |
| Sum of 16 steps within sampler | 1,867.00 s | 380.12 s |
| Audio and video decoding | 6.01 s | 5.93 s |
| MP4 export | 1.13 s | Included below |
| **Four prompts to MP4** | **31m 26s** (1,885.57 s summed) | **6m 44s** (403.64 s continuous) |

Both sampler timers start with text embeddings ready and stop when audio and video latents return. We synchronized CUDA at both boundaries. The ratio uses unrounded values, `1871.658988 / 387.344626 = 4.832025`. Step times are nested in the sampler. Upstream logs round each step to tenths of a second.

The upstream total adds separate measurements of encoding, sampling, decoding and export. Standalone tokenizer discovery failed initially. An explicit tokenizer path reproduced the input embeddings exactly. We excluded that failed lookup. The Atomic graph ran continuously and includes 1.32 s for export, instrumentation and other overhead. Both runs exclude model downloads, compilation and UI startup.

At the measured rental rate of $1.4522 per hour, the Atomic workflow cost about **$0.163 per batch or $0.041 per clip** with files already staged. This estimate excludes setup, idle time and network fees.

## What we held constant

- [41 verified shards](weights-sha256.txt) of [AtomicChat/MAGI-2-W3A8](https://huggingface.co/AtomicChat/MAGI-2-W3A8/tree/2476fcfcbb61c291b21a4711d5c9f92535259917), 214,730,047,936 bytes. Same files on one NVMe volume.
- Four Qwen3.5-27B W4A8 prompts, seeds 42–45. We compared the conditioning checksum and eight initial audio/video noise hashes. [Verification results](metrics.json).
- Euler with MAGI-2 shifted scheduling, video shift 7, audio shift 3, top-k 8, Flash H8, all 16 steps. No LoRA, preview or step reuse. Each 5 s request yields 65 frames at 12.5 fps, 640 × 352, 5.2 s, 44.1 kHz stereo.
- 14 GiB GPU cache and 144 GiB host cache. Atomic pinned up to 144 GiB within that host budget. Upstream used 256 experts per chunk, 4,096 tokens, prefetch, direct I/O and grouped MM enabled.

## What differed

We called [upstream’s public sampler](https://github.com/alisson-anjos/MAGI-2-ComfyUI/blob/1c3e9d2c3246bc332a4f85fb1e9d73ad475780c8/nodes.py#L1306-L1319) directly on a clean checkout. [42 Python file hashes](upstream-sources.json) identify the source. The upstream settings file documents the equivalent graph. Its [dispatch](https://github.com/alisson-anjos/MAGI-2-ComfyUI/blob/1c3e9d2c3246bc332a4f85fb1e9d73ad475780c8/backend/w4a8_ops.py#L3007-L3016) routes these 3-bit weights to the [per-expert path](https://github.com/alisson-anjos/MAGI-2-ComfyUI/blob/1c3e9d2c3246bc332a4f85fb1e9d73ad475780c8/backend/w4a8_ops.py#L3220-L3258).

Atomic ran inside the ComfyUI executor. Its timer includes starting the native process and returning tensors. It batches expert work across prompts, uses INT8 Tensor Cores, changes weight staging and fuses normalization and rotary operations. These changes were tested together. The measured gain cannot be assigned to any one kernel.

## Hardware and limits

| Resource | Configuration |
|---|---|
| GPU | GeForce RTX 5090, 32 GB, 400 W limit, PCIe 5.0 ×16 |
| CPU and memory | Ryzen 9 9950X, 16 cores, 32 threads, 186.3 GiB host RAM, 178.8 GiB container limit |
| Storage | 282 GiB volume, direct reads of 6.74 GB/s on one stream and 11.61 GB/s on four |
| Environment | Ubuntu 24.04.1, driver 620.70.06, Python 3.12.3, PyTorch 2.11.0+cu128, Triton 3.6.0, ComfyUI 0.50.0 |
| Peak observed GPU memory | Upstream 18.93 GiB, Atomic 26.72 GiB |
| Peak summed process RSS | Upstream 150.2 GiB, Atomic 155.5 GiB |

One-second telemetry covered the upstream sampler and the full Atomic workflow. It can miss brief peaks. Short Atomic probes preceded the benchmark. We retained the OS page cache between runs. There were no repeated runs or reversed order. Results apply to this Q3 batch and software pair.

### Measurement files

[Atomic telemetry](atomic-telemetry.csv) · [Upstream telemetry](upstream-telemetry.csv) · [Atomic sampler events](atomic-sampler.json) · [Text and noise checksums](input-checks.json) · [Interactive comparison ZIP](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.1.0/Atomic-MAGI-2-viewer.zip)

Each telemetry row records Unix time in seconds, memory in bytes except `gpu_mib`, GPU utilization in percent, power in watts, temperature in °C, clocks in MHz and PCIe generation and width. We sum `python_rss` and `denoiser_rss` per row and then take the maximum. RSS can include shared pages. Cgroup memory includes file cache. The sampler reports routed expert traffic separately from other reads.

## How similar were the clips?

| Seed | Subject | Luma SSIM | RGB PSNR | WAV cosine |
|---:|---|---:|---:|---:|
| 42 | Red panda | 0.845 | 23.2 dB | 0.994 |
| 43 | Lemon splash | 0.692 | 17.1 dB | 0.957 |
| 44 | Dragon | 0.751 | 22.6 dB | 0.991 |
| 45 | Mars | 0.872 | 23.7 dB | 0.971 |

We averaged SSIM over non-overlapping 8 × 8 luminance windows and all frames. PSNR uses decoded RGB frames. Audio cosine uses the original WAV waveforms before AAC encoding. These metrics measure similarity between the two Q3 runs. They cannot establish perceptual quality or equivalence to BF16 or Q4.

[Back to the node](../../README.md) · [License](../../LICENSE) · [Notice](../../NOTICE)
