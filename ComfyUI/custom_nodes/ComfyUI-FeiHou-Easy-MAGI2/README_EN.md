# ComfyUI-FeiHou-Easy-MAGI2

[中文](README.md) | **English**

Run MAGI-2, the 482B-parameter audio-video MoE model, inside ComfyUI.

- **One folder is everything**: UI, nodes and inference engine. No other MAGI-2 node pack is needed.
- **Media gallery**: 9 images, 3 videos and 3 audio clips, used the same way as Easy H3.
- **Three-level memory**: following the ideas of Strata and Basalt, the model is spread over VRAM, RAM and NVMe.

## Install

1. Put this folder in `ComfyUI/custom_nodes`.
2. The only dependency is `imageio-ffmpeg` (reference video and audio). Most ComfyUI installs already have it; otherwise run `pip install -r requirements.txt`.
3. Download the models, restart ComfyUI, and load the workflow marked `(English)` from the `workflow` folder. It saves the video with Video Combine V2 from [ComfyUI-FeiHou-Toolbox](https://github.com/FX-FeiHou/ComfyUI-FeiHou-Toolbox); any node that takes images, audio and a frame rate also works.

A recent ComfyUI is required, because sampling and decoding use its stock nodes.

| File | Size | Source | Folder |
| --- | --- | --- | --- |
| `magi2_qtip_2bit.safetensors`, or the sharded folder `qtip_2bit_sharded` | about 137 GB | [Alissonerdx/MAGI-2-ComfyUI](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI) | `models/diffusion_models` |
| `audio_latent_stats.safetensors` | under 1 KB | same | next to the main model |
| `qwen3.5_27b_w4a8_int.safetensors` | about 18 GB | same | `models/text_encoders` |
| `ear_vae_44k.pyt` | about 0.6 GB | `pretrained_weight` in [earlab/EAR_VAE](https://huggingface.co/earlab/EAR_VAE) | `models/vae` |
| `wan2.2_vae.safetensors` | about 1.4 GB | the usual ComfyUI Wan2.2 VAE | `models/vae` |

Files can be renamed: each list shows every weight file in its folder, and a wrong choice gives a clear message. Keep the main model on an NVMe SSD. INT8, NVFP4, W4A8, INT4, 1-bit and other quantized formats are detected automatically; see the table in the [Chinese README](README.md#支持的主模型). MAGI-2-preview (114B) is not supported.

## Nodes

| Node | Purpose |
| --- | --- |
| `FeiHouEasyMAGI2Loader` | Choose the models. 40 blocks show whether each layer sits in VRAM, RAM or on disk. |
| `FeiHouEasyMAGI2Lora` | Optional LoRA between the loader and Generate. Chain several to stack them. Put files in `models/loras`. |
| `FeiHouEasyMAGI2Media` | Upload reference images, videos and audio. |
| `FeiHouEasyMAGI2` | Prompt, mode, aspect ratio, resolution, duration, fps and seed. Type `@` to insert uploaded media; it is shown as a tag with a thumbnail. |
| `FeiHouEasyMAGI2Output` | Splits the settings into conditioning, latent, noise, VAEs and fps for the stock ComfyUI nodes. |
| `FeiHouEasyMAGI2Second` | Two-pass sampling: decodes the small first pass, enlarges the pictures and encodes them again for the second sampler. Sound is kept. See the Two-Pass workflow. |

- Official defaults: euler, simple, 16 steps, shift 7 for video and 3 for audio (built in, no shift node needed), no CFG.
- The workflow uses the 6-step LoRA by Alissonerdx, [magi2_dmd2_v3_4-6step_WIP_g0042.safetensors](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/loras/magi2_dmd2_v3_4-6step_WIP_g0042.safetensors) (108 MB, put it in `models/loras/Magi2`). It is still marked WIP. Use 8 steps for more detail; avoid 4, fast motion ghosts.
- Without that file, or for the best quality, select the LoRA node, press Ctrl+B to bypass it, and set `BasicScheduler` to 16 steps.
- Frame rates: 12.5, 15, 16, 20, 24, 25 and 30. The official code only offers 12.5 and 25; the others are not officially supported.
- Stock ComfyUI LoRA nodes have no effect here.
- Expert layers run in a GPU program that PyTorch compiles on first use (RTX 30 series or newer, no CUDA install needed). Other cards, and NVFP4, BF16 and grouped INT4 files, use the plain code.
- Keep `ModelAttentionBackend` on comfy kitchen attention (INT8, error below 1%). It needs an RTX 20 series card or newer. PyTorch attention is much slower on Windows for long videos.
- Some options and messages are only in Chinese. The note inside the English workflow explains the options.

## Problems

- **Windows with 48 GB of RAM or less**: the nodes do not use pinned memory, because it can cause CUDA OOM errors while VRAM is still free. Transfers are a little slower. If a machine with more RAM has the same problem, start ComfyUI with `--disable-pinned-memory`; the nodes follow it.
- **Out of VRAM**: close other programs that use VRAM, then set `vram_reserve_gb` to about 2, or lower the resolution or duration.
- **Low on RAM**: raise `ram_reserve_gb`, or set `tier_mode` to 省内存 (use less RAM).
- **Decoding failed**: keep the seed and settings and run again; sampling is not repeated.

## License

The node pack is GPL-3.0. The inference code was written for this pack and contains no Sand AI code or weights. MAGI-2 weights and outputs are covered by the MAGI Model Community License: non-commercial use only, and commercial use needs written permission from Sand AI.
