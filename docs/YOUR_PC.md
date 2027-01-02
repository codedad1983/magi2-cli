# Your PC

Find your card, then your RAM. The nodes read both by themselves, so in most cases you change nothing.

## Which version?

| Card | 32 GB of RAM | 64 GB | 128 GB | 256 GB |
| --- | --- | --- | --- | --- |
| **12 to 16 GB** (RTX 4070, 4080, 5080) | QTIP-1.5-Mix | QTIP-1.5-Mix or Per-Expert 1.8b | QTIP 2-bit or **Per-Expert 1.8b / 2.2b** | QTIP 2-bit or **Per-Expert 3b / 3.4b** |
| **24 GB** (RTX 3090, 4090) | QTIP-1.5-Mix | QTIP 2-bit or Per-Expert 1.8b | QTIP 2-bit or **Per-Expert 1.8b / 2.2b** | **Per-Expert 3b / 3.4b** or QTIP 2-bit |
| **32 GB** (RTX 5090) | QTIP-1.5-Mix | QTIP 2-bit or Per-Expert 1.8b | QTIP 2-bit or **Per-Expert 1.8b / 2.2b** | **Per-Expert 3.4b** (or W4A8 / QTIP 2-bit) |

These are starting points; we tested the RTX 4090 and RTX 5090 most. **QTIP** works out of the box with zero extra install; **EntroPack Per-Expert** (NVIDIA only, requires `python install_entropack.py` once) gives noticeably lower quantization error at the same size (and `Per-Expert 3.4b` beats `W4A8` in error while using ~39 GB less RAM/disk).

Commands, in the folder `ComfyUI/custom_nodes/MAGI-2-ComfyUI`:

| Version | Command |
| --- | --- |
| QTIP 2-bit, 128 GiB | `python download_models.py` |
| QTIP-1.5-Mix, 105 GiB | `python download_models.py --quant qtip15` |
| W4A8, 256 GiB | `python download_models.py --quant w4a8` |
| Ternary, 115 GiB | `python download_models.py --quant lf-ternary` |
| **EntroPack Per-Expert 1.8b**, 124 GB *(128 GB RAM)* | `python download_models.py --quant entropack-pe-1.8b` |
| **EntroPack Per-Expert 2.2b**, 147 GB *(128–192 GB RAM)* | `python download_models.py --quant entropack-pe-2.2b` |
| **EntroPack Per-Expert 3b**, 193 GB *(256 GB RAM)* | `python download_models.py --quant entropack-pe-3b` |
| **EntroPack Per-Expert 3.4b**, 217 GB *(256 GB+ RAM, lowest error we measured)* | `python download_models.py --quant entropack-pe-3.4b` |
| EntroPack 8b, 486 GB *(workstations; no video made with it yet)* | `python download_models.py --quant entropack-8b` |

On a low-end PC, take QTIP-1.5-Mix. Ternary still works, but it is the larger download of the two and has less fine detail. For **EntroPack** versions, run `python install_entropack.py` once first (NVIDIA cards only; never modifies `torch`), and on RTX 40/50 cards try `entropack_compute` → **`INT8 (Fast)`** in *Load Model*. See [docs/ENTROPACK.md](ENTROPACK.md#per-expert-entropack) for the full quality comparison.

## Why RAM matters

The model is larger than the memory of any home card. In every step, the part that does not fit in card memory and RAM comes from the SSD.

| Your RAM | What happens |
| --- | --- |
| 32 GB | Almost everything comes from the SSD. Its speed sets the pace |
| 64 GB | About a third of QTIP 2-bit stays in RAM |
| 128 GB | With a 24 to 32 GB card, almost all of QTIP 2-bit stays in memory. The SSD is hardly used after the first step |
| 256 GB | QTIP 2-bit fits completely. W4A8 fits for the most part |

Set `ram_gb` in *MAGI-2 · Load Model* as in the [setup guide](../SETUP_GUIDE.md#memory). Too much makes the PC slow.

## Times we measured

RTX 5090, 5 seconds at 12.5 frames per second, with sound. Reading a new prompt adds up to 20 seconds to some of these.

| Size | Steps | Version | RAM of the PC | Time |
| --- | ---: | --- | ---: | ---: |
| 640×352 | 6, with the LoRA | QTIP 2-bit | 188 GB | 3 min 13 s |
| 640×352 | 8, with the LoRA | QTIP-1.5-Mix | 106 GB | 2 min 57 s |
| 640×352 | 16 | QTIP 2-bit | 80 GB | 9 min |
| 1280×720 | 6, with the LoRA | QTIP 2-bit | 188 GB | 8 min 36 s |
| 1280×720 | 8, with the LoRA | QTIP-1.5-Mix | 106 GB | 9 min 28 s |

### With `Mamad Attention` (new default) + EntroPack `INT8 (Fast)`

Measured on RTX 4090 and RTX 5090, 8 steps without a LoRA (`unipc2_bh2_logsnr`, `magi2_shifted`):

| Card | Size | Version | Attention / MoE | Warm Step | Peak VRAM |
| --- | --- | --- | --- | ---: | ---: |
| RTX 4090 (24 GB) | 1024×576, 5 s @ 25 fps | Per-Expert 3.4b *(100 GB RAM cap)* | `Default` / `BF16` | `97.9 s` | `16.45 GiB` |
| RTX 4090 (24 GB) | 1024×576, 5 s @ 25 fps | Per-Expert 3.4b *(100 GB RAM cap)* | **`Mamad Attention` / `INT8 (Fast)`** | **`59.7 s`** (`9m30s` cold) | `16.45 GiB` |
| RTX 4090 (24 GB) | 1024×576, 5 s @ 25 fps | Per-Expert 3.4b *(100 GB RAM cap)* | **`Spark 30% (Kitchen)` / `INT8 (Fast)`** | **`52.6 s`** (`8m45s` cold) | `16.45 GiB` |
| RTX 5090 (32 GB) | 1280×720, 15 s @ 12.5 fps | EntroPack 3.4b *(78 GB RAM)* | **`Mamad Attention` / `INT8 (Fast)`** | **`132.1 s`** (`~18.4 min` / 8 st) | `26.4 GiB` |
| RTX 5090 (32 GB) | 1280×720, 15 s @ 12.5 fps | EntroPack 3.4b *(78 GB RAM)* | **`Spark 30% (Kitchen)` / `INT8 (Fast)`** | **`99.3 s`** (`~14.8 min` / 8 st) | `27.3 GiB` |

## Long videos at 1280×720

A video that does not fit on the card keeps a part of its working memory in RAM. *Auto* does this by itself; the video stays the same, but every step takes longer.

20 seconds at 1280×720 on an RTX 5090 with 80 GB of RAM took **34 min 39 s**:

| Setting | Value |
| --- | --- |
| Model | QTIP 2-bit |
| LoRA | DMD2 v3, strength 1.0 |
| Steps | 6, `euler`, `magi2_shifted` |
| Shift | video 7, audio 3 |
| `attention_backend` | `Mamad Attention` (new default: fast dense INT8 on RTX 30/40/50 & A100, zero extra installs) or `Spark` (30%, fastest on 10–20 s 720p clips). With `Default`, a step takes 2–3× as long |
| `vram_preset`, `ram_gb` | *Auto*, `0` |
| Size | 1280×720, 20 s, 12.5 fps |

This needs about 20 GB of free card memory and 11 GB of free RAM on top of the model. We have not tried it on a 24 GB card yet. Write the prompt as timed shots.

We have not timed other home cards yet. Do you have one? [Tell us your card, RAM, SSD and time](https://github.com/alisson-anjos/MAGI-2-ComfyUI/issues).

## A slow SSD

- Put the model on your fastest NVMe SSD: `python download_models.py --dir D:/magi2`
- Use the [6-step LoRA](../DISTILL_LORAS.md): fewer steps, less to read
- Make several videos in one run with [`t2v_multi_prompt_batch.json`](https://github.com/alisson-anjos/MAGI-2-ComfyUI/blob/main/examples/t2v_multi_prompt_batch.json). They share what is read

A hard disk or a network drive is too slow.

## Windows

PyTorch for Windows usually comes without FlashAttention. On NVIDIA RTX 30/40/50 cards, **`Mamad Attention`** (the default) runs its precompiled CUDA INT8 kernels natively on Windows — even without FlashAttention or Triton (using a built-in PyTorch GPU packer fallback). Older cards automatically fall back to memory-efficient PyTorch attention (same result, slower).

Without Triton every step takes longer too (especially for QTIP/EntroPack experts). The console tells you if it is missing. Install it in the Python of your ComfyUI: `pip install triton-windows`. Read [its page](https://pypi.org/project/triton-windows/) first, because the version has to match your PyTorch.

## AMD cards (experimental)

The nodes start on AMD cards with the ROCm build of PyTorch. This was contributed by [patientx](https://github.com/alisson-anjos/MAGI-2-ComfyUI/pull/10) and tested on one card: an RX 6800 (16 GB) on Windows 10, with QTIP 1.5-Mix.

- **RX 5000 and RX 6000:** the experts are computed with rocBLAS, because the faster kernels can close ComfyUI on these cards. Slower than on a similar NVIDIA card
- **RX 7000 and RX 9000:** the faster kernels are used, but nobody has reported a test yet. If ComfyUI closes, set the environment variable `MAGI2_ROCM_GEMM=rocblas`
- **EntroPack, Per-Expert included:** NVIDIA only for now, its decoder needs CUDA. Use a QTIP version

## Out of memory

If the card fills up during a step, the nodes repeat only that step with less memory. If decoding fails, the finished video is saved in `output/magi2_saved`: open it with *MAGI-2 · Load Saved Clip* and connect it to *MAGI-2 · Decode*.

- **Card:** update the nodes and leave `vram_preset` at *Auto (Detect GPU)*. It chooses how much of the model stays on the card and how many experts are computed at a time, and the sampler panel shows both. `vram_cache_gb`, `experts_per_batch` and `token_chunk` count only with *Manual*. Still too much? Choose a smaller size or a shorter video
- **RAM:** close the browser and other large programs, or lower `ram_gb`
