# ComfyUI-MAGI2Wrapper

[Sand AI’s MAGI-2](https://huggingface.co/sand-ai/MAGI-2) generates video and stereo audio together. These ComfyUI nodes stream the 482B model from an SSD to a single GPU.

[Watch the renders](https://mesmer.tools/blog/magi-2) · [Workflows](#choose-a-workflow) · [Multi-GPU](#multi-gpu-experimental) · [GPU benchmarks](BENCHMARKS.md)

## Get started

Use an NVIDIA Ampere or newer GPU, CUDA PyTorch 2.8+ and a recent ComfyUI with **Create Video** and **Save Video**. A single step can read over 200 GB, so use a local NVMe drive if you can.

Budget **290 GB** for NVFP4, Qwen3.5-27B Q4_K_M and both decoders. NVFP4 works without native FP4 hardware. To save 27 GB, change `--format nvfp4` to `--format int4` and use the [INT4 workflows](#choose-a-workflow).

Run these commands from the `ComfyUI` folder using ComfyUI’s Python. On Windows portable, replace `python` with `..\python_embeded\python.exe`.

```bash
git clone https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper custom_nodes/ComfyUI-MAGI2Wrapper
python -m pip install -r custom_nodes/ComfyUI-MAGI2Wrapper/requirements.txt
python custom_nodes/ComfyUI-MAGI2Wrapper/download.py --format nvfp4 --text-encoder q4_k_m --dry-run
```

The last command checks free space. **Run it again without `--dry-run` to download.** Add `--i2v` for a starting frame (+2.82 GB) or `--r2v` for both first frames and references (+4.98 GB with GGUF).

1. Restart ComfyUI. Open **Workflow → Browse Workflow Templates** and pick **MAGI-2_NVFP4_480p_T2V**, or drag [the JSON file](examples/MAGI-2_NVFP4_480p_T2V.json) onto the canvas.
2. Edit **Describe motion and sound**. Leave memory settings on automatic and queue the workflow.
3. Find the MP4 in `ComfyUI/output/video/MAGI-2/`. The templates use 16 steps at 12.5 fps. A five-second request rounds up to 65 frames (5.2 seconds).

## Multi-GPU (experimental)

Multi-GPU parallel inference for **2, 4 or 8 NVIDIA GPUs** (optimized for **SwiGLU-535**, **W4A8 + INT8 Dense Hybrid**, **NVFP4** and **INT8 ConvRot** on Linux, with automatic RAM/VRAM planning, warnings and fallback) lives on the [`feat/multi-gpu-parallel`](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/tree/feat/multi-gpu-parallel) branch. **You need to switch to that branch to use it** — it is not merged into `main` yet.

```bash
# Fresh install on the multi-GPU branch
git clone -b feat/multi-gpu-parallel https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper custom_nodes/ComfyUI-MAGI2Wrapper

# Or switch an existing install
cd custom_nodes/ComfyUI-MAGI2Wrapper
git fetch origin feat/multi-gpu-parallel
git checkout feat/multi-gpu-parallel
```

Restart ComfyUI normally (no `torchrun` or manual environment variables required), connect **MAGI-2 Multi-GPU** to **MAGI-2 Load Model**, and queue your workflow. See the [multi-GPU branch README](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/blob/feat/multi-gpu-parallel/README.md) for GPU/quant recommendations, memory guidelines and templates.

## Choose a workflow

**T2V** starts from a prompt. **I2V** uses one image as the opening frame, taking only the first image in a batch. **[R2V](#reference-to-video)** takes multiple images, videos or audio clips and leaves the opening frame up to the model.

Pick one transformer. Sizes exclude the text encoder and decoders.

| Transformer | Disk | `--format` | 848 × 480 | 1280 × 720 |
| --- | ---: | --- | --- | --- |
| [SN-QTIP-LDLQ-258](https://huggingface.co/mesmertech/MAGI-2-SN-QTIP-LDLQ-258) *(2.31 bpp, consumer-GPU champion)* | 144.8 GiB | `ldlq258` | Select `MAGI-2-SN-QTIP-LDLQ-258` in any 480p template | Select `MAGI-2-SN-QTIP-LDLQ-258` in any 720p template |
| [SN-QTIP-282](https://huggingface.co/mesmertech/MAGI-2-SN-QTIP-282) *(2.61 bpp)* | 177.2 GiB | `qtip282` | Select `MAGI-2-SN-QTIP-282` in any 480p template | Select `MAGI-2-SN-QTIP-282` in any 720p template |
| [INT4 ConvRot](https://huggingface.co/mesmertech/MAGI-2-INT4-ConvRot) | 244.85 GB | `int4` | [T2V](examples/MAGI-2_INT4-ConvRot_480p_T2V.json) · [I2V](examples/MAGI-2_INT4-ConvRot_480p_I2V.json) · [R2V](examples/MAGI-2_INT4-ConvRot_480p_R2V.json) | [T2V](examples/MAGI-2_INT4-ConvRot_720p_T2V.json) · [I2V](examples/MAGI-2_INT4-ConvRot_720p_I2V.json) · [R2V](examples/MAGI-2_INT4-ConvRot_720p_R2V.json) |
| [NVFP4](https://huggingface.co/mesmertech/MAGI-2-NVFP4) | 272.25 GB | `nvfp4` | [T2V](examples/MAGI-2_NVFP4_480p_T2V.json) · [I2V](examples/MAGI-2_NVFP4_480p_I2V.json) · [R2V](examples/MAGI-2_NVFP4_480p_R2V.json) | [T2V](examples/MAGI-2_NVFP4_720p_T2V.json) · [I2V](examples/MAGI-2_NVFP4_720p_I2V.json) · [R2V](examples/MAGI-2_NVFP4_720p_R2V.json) |
| [W4A8 ConvRot](https://huggingface.co/mesmertech/MAGI-2-W4A8-ConvRot) | 274.98 GB | `w4a8` | [T2V](examples/MAGI-2_W4A8-ConvRot_480p_T2V.json) · [I2V](examples/MAGI-2_W4A8-ConvRot_480p_I2V.json) · [R2V](examples/MAGI-2_W4A8-ConvRot_480p_R2V.json) | [T2V](examples/MAGI-2_W4A8-ConvRot_720p_T2V.json) · [I2V](examples/MAGI-2_W4A8-ConvRot_720p_I2V.json) · [R2V](examples/MAGI-2_W4A8-ConvRot_720p_R2V.json) |
| [SwiGLU-535](https://huggingface.co/mesmertech/MAGI-2-SwiGLU-535) | 275.73 GB | `swiglu535` | Select `MAGI-2-SwiGLU-535` in any 480p template | Select `MAGI-2-SwiGLU-535` in any 720p template |
| [INT8 ConvRot](https://huggingface.co/mesmertech/MAGI-2-INT8-ConvRot) | 485.84 GB | `int8` | [T2V](examples/MAGI-2_INT8-ConvRot_480p_T2V.json) · [I2V](examples/MAGI-2_INT8-ConvRot_480p_I2V.json) · [R2V](examples/MAGI-2_INT8-ConvRot_480p_R2V.json) | [T2V](examples/MAGI-2_INT8-ConvRot_720p_T2V.json) · [I2V](examples/MAGI-2_INT8-ConvRot_720p_I2V.json) · [R2V](examples/MAGI-2_INT8-ConvRot_720p_R2V.json) |

For I2V, upload a photo or copy [aviator.png](examples/media/aviator.png) into `ComfyUI/input/`. Keep **Encode First Frame** and **Sampler** at the same resolution, with both dimensions divisible by 16.

For the ComfyUI API, send the matching [`*_api.json`](examples/api/) as the `prompt` object.

### Reference to video

| [ref_1 · Pilot](examples/media/aviator.jpg) | [ref_2 · Fox](examples/media/fox.jpg) | [Watch Wing Walker with sound](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/benchmarks/rtx5090/wing-walker.mp4) |
| :---: | :---: | :---: |
| ![Pilot](examples/media/aviator.jpg) | ![Fox](examples/media/fox.jpg) | [![Generated clip](examples/benchmarks/rtx5090/wing-walker.jpg)](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/benchmarks/rtx5090/wing-walker.mp4) |

[Workflow](examples/benchmarks/rtx5090/wing-walker-workflow.json) · [API](examples/benchmarks/rtx5090/wing-walker-api.json) · [Timings](examples/benchmarks/rtx5090/wing-walker-results.json) · NVFP4 · 848 × 480 · 12.5 fps · 5.2s · RTX 5090 · **12m 36s**

Already have T2V or I2V? Run this once from `ComfyUI/` and restart ComfyUI. It reuses your transformer, text encoder and any installed Wan VAE.

```bash
python custom_nodes/ComfyUI-MAGI2Wrapper/download.py --r2v-only
```

Drag the Wing Walker MP4 or an R2V workflow onto ComfyUI. Copy [aviator.jpg](examples/media/aviator.jpg) and [fox.jpg](examples/media/fox.jpg) to `ComfyUI/input/` or drop your own images onto the two loaders. Refer to them in order, e.g. “The pilot from ref_1 holds out her glove. The fox from ref_2 hops onto the wing and sniffs it.”

- Each image in a batch gets its own number. Chain **Reference Image**, **Reference Video** and **Reference Audio** for more inputs. Videos can include sound or use a separate audio track. [Clip lengths and limits](https://github.com/SandAI-org/MAGI-2#references)
- Connect the last `references` output to **Text Encode** and **Encode References**. Connect `ref_latents` to **Sampler**. To fix the opening shot too, connect **Encode First Frame** to `first_frame`.
- Start with one or two images. Longer references add tokens to every sampling step.

## Model files

The installer uses `ComfyUI/models/magi2/`. If you already have the transformer, add `--components-only`. For [Sand AI’s original weights](https://huggingface.co/sand-ai/MAGI-2) (965 GB), use `--format bf16` and select `MAGI-2` in **Load Model**.

<details>
<summary>Manual install and external SSD paths</summary>

Keep all 41 shards, the index and the audio statistics together.

```text
ComfyUI/models/magi2/
  MAGI-2-NVFP4/
    model.safetensors.index.json
    model-00001-of-00041.safetensors … model-00041-of-00041.safetensors
    audio_latent_stats.safetensors
  Qwen3.5-27B-Q4_K_M.gguf
  qwen35-tokenizer/                   (GGUF without R2V)
  qwen35-vision/                      (R2V with GGUF, includes tokenizer)
  turbo_vae/
    model.safetensors
    config.json
  ear_vae.pyt
  Wan2.2_VAE.pth                       (I2V and visual references)
```

Use [Turbo-VAED](https://huggingface.co/sand-ai/MAGI-2-TurboVAED) for video, [EAR VAE 44 kHz](https://huggingface.co/earlab/EAR_VAE/blob/main/pretrained_weight/ear_vae_44k.pyt) for audio (rename to `ear_vae.pyt`) and the original [Wan 2.2 VAE](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B/blob/main/Wan2.2_VAE.pth) for the first frame and visual references.

For `--models-dir /mnt/ssd/models/magi2`, add this to `extra_model_paths.yaml` and restart ComfyUI.

```yaml
video_models:
    base_path: /mnt/ssd/
    magi2: models/magi2/
```

</details>

### Smaller prompt encoders

MAGI-2 needs [Qwen3.5-27B](https://huggingface.co/Qwen/Qwen3.5-27B). Smaller Qwen models have incompatible features. Use `--text-only` with `--text-encoder` to switch between [GGUF](https://huggingface.co/unsloth/Qwen3.5-27B-GGUF) (`q4_k_m`, `q5_k_m`, `q6_k`, `q8_0`), `fp8`, `gptq`, `awq` or `bf16` (the installer default).

Already have Qwen? Use `--text-encoder skip`. **MAGI-2 Text Encode** looks in `models/magi2` and `models/text_encoders`. Select the encoder explicitly if you have several. For GGUF, keep the original filename, use a single unsplit file and run `download.py --tokenizer-only` or `download.py --r2v-only` before going offline.

## Working with limited VRAM

**MAGI-2 Block Swap** picks limits per clip. Look for `MAGI-2 planned` in the console. For automatic settings, set `experts_per_batch` and `token_chunk` to `0` and both cache sizes to `-1`. A cache size of `0` disables that cache.

- If sampling runs out of memory, try 8 experts and 256 tokens per chunk. Shorten the clip or try the 640 × 352 INT4 starters ([T2V](examples/t2v.json) · [I2V](examples/i2v.json)).
- If decoding runs out of memory, set `tile_size` to `256` and leave `keep_cache` off. A tile size of `0` tries a full frame.
- If GPU usage is low, check disk activity. On Linux, `ComfyUI read` shows how much each step read from storage.

## Sample renders

| [![Avalanche](examples/benchmarks/rtx4090/avalanche.jpg)](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/benchmarks/rtx4090/avalanche.mp4) | [![Crossfire](examples/media/crossfire.jpg)](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/media/crossfire.mp4) |
| :--- | :--- |
| [Avalanche workflow](examples/benchmarks/rtx4090/avalanche-workflow.json) · NVFP4 · 480p · 5.2s<br>RTX 4090 · 21m 13s | [Crossfire workflow](examples/media/crossfire-workflow.json) · INT8 ConvRot · 720p · 10s<br>RTX PRO 6000 · 51m 35s |

Click a preview for the MP4 with sound. [Filter the gallery by GPU, quant, resolution and fps](https://mesmer.tools/blog/magi-2) · [Action prompt examples](examples/PROMPTS.md)

### What has been tested

We’ve rendered [16-step clips](examples/data/gallery.json) with all four quants on Linux. [Windows tests](.github/workflows/ci.yml) cover the CPU paths only. The [480p](tests/results/nvfp4-480p-memory.json) and [720p](tests/results/nvfp4-720p-memory.json) memory tests ran one step on a 96 GB GPU with a software cap. Full renders on 6 GB and 8 GB cards remain unverified.

## Credits and terms

This independent wrapper adapts [Sand AI’s MAGI-2 inference code](https://github.com/SandAI-org/MAGI-2/tree/bb7cae9e853ea0e598c585470ec6cc4bbeffaffe) for streaming on one GPU. The node design follows [Kijai’s WanVideoWrapper](https://github.com/kijai/ComfyUI-WanVideoWrapper) and the quant formats follow [Comfy Kitchen](https://github.com/Comfy-Org/comfy-kitchen).

**Non-commercial use only.** The [MAGI Model Community License](LICENSE) includes acceptable use and model training restrictions. Commercial use requires separate authorization from Sand AI. See [NOTICE](NOTICE) and [third-party licenses](THIRD_PARTY_LICENSES.md). Auxiliary models have separate terms.

Copyright © 2026 SANDAI PTE. LIMITED. All rights reserved.
