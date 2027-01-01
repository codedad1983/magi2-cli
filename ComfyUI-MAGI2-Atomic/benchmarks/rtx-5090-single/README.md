# RTX 5090 · one prompt to one MP4

A yellow Labrador on Mars, seed **45**. Each row is one complete graph on the same RTX 5090, with 16 Euler steps, no LoRA and no step reuse. Each MP4 has 65 frames at 640 × 352, 12.5 fps, and 5.2 seconds of 44.1 kHz stereo audio.

**Q3 used 60.25 GB less storage than Q4** and took 28.9% less time through MP4 in this run. Both used the same INT8 MoE kernel family.

[**Frame quality report**](../rtx-5090-quality/) · [Interactive quality charts](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.1.0/MAGI-2-RTX-5090-quality.html) · [Timing CSV](comparison.csv) · [Every step CSV](steps.csv) · [File checksums](SHA256SUMS) · [Hardware](../rtx-5090-q3/#hardware-and-limits) · [Four-prompt benchmark](../rtx-5090-q3/)

| Checkpoint | Size | Native path | Sampler | Through MP4 | Peak GPU | Peak RSS | Expert reads | Graph cost |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| [Q2 · QuIP# E8P](q2/) | 137.27 GB | E8P · BF16 MMA | 153.04 s | **2m 43s** | 22.33 GiB | 116.79 GiB | 125.93 GB | USD 0.066 |
| [Q3 · W3A8](q3/) | 214.73 GB | INT8 MoE | 157.64 s | **2m 49s** | 22.75 GiB | 155.60 GiB | 746.57 GB | USD 0.068 |
| [Q4 · W4A8](q4/) | 274.98 GB | INT8 MoE | 227.87 s | **3m 58s** | 22.65 GiB | 157.44 GiB | 1,684.81 GB | USD 0.096 |

**Graph cost** is elapsed time at USD 1.4522/h. It excludes rental setup, weight downloads, network charges, failed attempts and idle time. GPU memory and summed process RSS are sampled once per second. RSS can count shared pages more than once. Expert reads count direct storage I/O for routed weights only. Sizes and disk traffic use decimal GB.

## Video and evidence

[![MAGI-2 on the same RTX 5090 with Q2 E8P, Q3 W3A8 and Q4 W4A8, seed 45.](../../docs/single-clip-comparison.jpg)](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.1.0/MAGI-2-RTX-5090-Q2-Q3-Q4.mp4)

[Watch Q2, Q3 and Q4](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.1.0/MAGI-2-RTX-5090-Q2-Q3-Q4.mp4) · [Download the interactive viewer](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.1.0/MAGI-2-RTX-5090-Q2-Q3-Q4-viewer.zip) · [SHA-256](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.1.0/MAGI-2-RTX-5090-Q2-Q3-Q4-SHA256SUMS.txt)

[Compare locally](index.html) after cloning or downloading the folder. Choose **All** or switch checkpoints at the current frame. The audio menu changes the original stereo track. GitHub displays the HTML source in its file viewer.

| Run | Stereo video | Reproduce | Measurement | Events | Telemetry |
|---|---|---|---|---|---|
| Q2 | [Watch MP4](https://raw.githubusercontent.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/main/benchmarks/rtx-5090-single/q2/labrador.mp4) | [API graph](q2/workflow.json) | [Timings and hashes](q2/metrics.json) | [16 steps](q2/sampler.json) | [1 Hz](q2/telemetry.csv) |
| Q3 | [Watch MP4](https://raw.githubusercontent.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/main/benchmarks/rtx-5090-single/q3/labrador.mp4) | [API graph](q3/workflow.json) | [Timings and hashes](q3/metrics.json) | [16 steps](q3/sampler.json) | [1 Hz](q3/telemetry.csv) |
| Q4 | [Watch MP4](https://raw.githubusercontent.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/main/benchmarks/rtx-5090-single/q4/labrador.mp4) | [API graph](q4/workflow.json) | [Timings and hashes](q4/metrics.json) | [16 steps](q4/sampler.json) | [1 Hz](q4/telemetry.csv) |

## Timing breakdown in seconds

| Run | Text | First step | Median steps 2–16 | Sum of 16 | Decode | Export and other | Full graph |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q2 | 6.47 | 21.44 | 8.44 | 147.76 | 3.31 | 0.35 | 163.16 |
| Q3 | 7.36 | 28.75 | 8.11 | 150.44 | 3.61 | 0.37 | 168.98 |
| Q4 | 5.40 | 33.57 | 12.44 | 220.78 | 3.30 | 0.97 | 237.54 |

The sampler includes process startup, 16 steps and returning the two latent tensors. The continuous graph timer also includes text encoding, both decoders, export and measurement copies. Network downloads, compilation and ComfyUI startup are outside the timer.

## How similar are these clips?

| Pair | Luma SSIM | RGB PSNR | Audio cosine |
|---|---:|---:|---:|
| Q2 vs Q3 | 0.729 | 20.41 dB | 0.894 |
| Q2 vs Q4 | 0.674 | 19.25 dB | 0.716 |
| Q3 vs Q4 | 0.679 | 19.50 dB | 0.681 |

These descriptive metrics compare decoded MP4s frame by frame and sample by sample. We used 65 frames, non-overlapping 8 × 8 luma windows, the RGB mean square error across all frames and the first 229,320 stereo samples per channel after AAC decoding. Differences in subject movement and sound timing count as differences here, even if both outputs look and sound plausible. There is no full-precision reference or perceptual rating.

[Frame scores](similarity.json) · [Recompute](compare_media.py) with `python3 compare_media.py` and the `numpy` and `av` packages.

## Protocol

> A yellow Labrador retriever wearing a tiny astronaut helmet bounds across a red Martian desert at sunset, kicking up dust, then sits and tilts its head at the camera. Low tracking shot, warm rim light, soft wind and playful breathing. No speech or music.

We checked the Qwen conditioning and both initial noise hashes against the Q3 reference. All runs request 14 GiB of VRAM and 144 GiB of pinned host cache. The recorded cache settings and head counts are in each sampler report. The RTX 5090 had a 400 W power limit, PCIe 5.0 ×16, a Ryzen 9 9950X, 178.8 GiB of available host RAM and NVMe storage.

Q3 ran while the first Q4 shards were downloading. An earlier Q3 attempt stopped in the measurement script after sampling, before MP4 export. We report the complete retry. The 282 GiB volume could hold the Q4 checkpoint after staging the same text encoder in temporary host memory. We released that copy after verifying identical text conditioning, before the sampler allocated its cache. A missing model directory link interrupted an initial Q4 launch before denoising. We then measured one continuous graph with the corrected path. Q2 uses QuIP# E8P with BF16 matrix multiplication and fused normalization. Q3 and Q4 use INT8 MoE. These runs compare each checkpoint with its supported native path. They do not isolate bit width.

One seed per checkpoint shows what happened for this prompt. No claim of average speed, visual equivalence or audio quality follows from a single draw. The **4.83×** result belongs to the separate [Q3 engine comparison](../rtx-5090-q3/).

[All benchmarks](../) · [License](../../LICENSE) · [Notice](../../NOTICE)
