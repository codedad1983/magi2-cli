# Which weights?

*Download* in *Load Model* proposes the best weights that fit your SSD. If you already have one of these files, you need no other.

| File | Size | From | Choose it |
|---|---|---|---|
| `magi2_1-2-4bit.safetensors` | 318 GB | [Mamad8](https://huggingface.co/Mamad8/MAGI-2-experts-1-2-4-bit) | for the best quality, above all of the sound, and the shortest times |
| `magi2_qtip_2bit.safetensors` | 137 GB | [Alissonerdx](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/tree/main) | with less space on the SSD |
| `magi2_qtip_15_mix.safetensors` | 113 GB | Alissonerdx | with the least space |
| [EntroPack](#entropack) | 114 to 213 GB | Alissonerdx | if you have it, or to mix sizes |
| `magi2_w4a8_int.safetensors` | 275 GB | Alissonerdx | for 4 bits everywhere, or if you have it. It reads three times as much per step, so it needs a very fast SSD |
| [INT4 ConvRot](https://huggingface.co/mesmertech/MAGI-2-INT4-ConvRot), experimental | 245 GB | mesmertech | if you have it: the folder with its 41 parts and index |

`model` in *Load Model* on auto takes our file if it is there, otherwise the smallest one from Alissonerdx. A name you choose always wins. Leave `trunk` on auto.

With every file but ours, use 896×512 or larger: at 640×368, small faces break.

## Download

Press *Download* in *Load Model*. To get other weights later, right-click the node and choose *Download weights*. They go into ComfyUI's folder `models`, or one from `extra_model_paths.yaml`, and every file is checked.

Without a browser, with ComfyUI's Python (on Windows with ComfyUI portable, double-click `download_windows.bat` in the folder of these nodes):

```bash
python custom_nodes/ComfyUI-MAGI2-Mamad/download.py
```

`--yes` doesn't ask, `--weights mix` chooses, `--help` shows the rest. If Hugging Face is blocked where you live, set `HF_ENDPOINT` to a mirror, also for ComfyUI.

### By hand

Leave out what you already have. The second line can be another file of the table above.

```bash
cd models
hf download Mamad8/MAGI-2-experts-1-2-4-bit magi2_1-2-4bit.safetensors --local-dir diffusion_models
hf download Alissonerdx/MAGI-2-ComfyUI qwen3.5_27b_w4a8_int.safetensors --local-dir text_encoders
curl -L --create-dirs -o vae/wan2.2_vae.safetensors https://huggingface.co/Comfy-Org/Wan-2.2/resolve/main/split_files/vae/wan2.2_vae.safetensors
curl -L --create-dirs -o magi2/ear_vae.pyt https://huggingface.co/earlab/EAR_VAE/resolve/main/pretrained_weight/ear_vae_44k.pyt
```

| File | Size | What it does |
|---|---|---|
| `magi2_1-2-4bit` | 318 GB | MAGI-2. Put it on your fastest SSD; a link works |
| `qwen3.5_27b_w4a8_int` | 18.3 GB | reads the prompt |
| `wan2.2_vae` | 1.4 GB | makes the pictures |
| `ear_vae.pyt` | 0.6 GB | makes the sound |

Optional: the [LoRA for 8 steps](workflows/lora-8-steps.md), the [refiner](workflows/refiner.md), and the [two networks that enlarge small steps](https://huggingface.co/Mamad8/Wan2.2-Latent-Upscaler), `wan2.2_latent_upscaler_v1_mamad8.safetensors` (60 MB) and `wan2.2_latent_upscaler_v2_mamad8.safetensors` (224 MB), for [*Small Steps*](workflows/30-seconds.md#smaller-first-steps-in-other-clips).

## EntroPack

Put one [EntroPack file](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/tree/main), such as `entropack_2.3b_unified.safetensors`, into `models/diffusion_models` and choose it in *Load Model*. No extra Python packages are needed.

| Bits | 1.7 | 2 | 2.3 | 3 | 3.4 |
|---|---|---|---|---|---|
| Size | 114 GB | 131 GB | 149 GB | 190 GB | 213 GB |

**In parts:** keep all 41 files and `model.safetensors.index.json` in one folder under `models/diffusion_models` and choose the folder.

**To mix sizes:** replace a part with the part of the same number from another size. Keep its file name and the index.

## What is different

| | Our file | QTIP | 4-bit file |
|---|---|---|---|
| Bits per expert weight | 1.58 on average, chosen for every expert and step | 2 for all, or 1.5 and 2 in the Mix | 4 for all |
| `quality`, `bits`, `min_bits` | work | change nothing | change nothing |
| Read per step, with 32 GB of RAM | 80 to 90 GB | 114 GB, Mix 102 GB | 250 GB |
| 5 seconds at 896×512 on an RTX 4090 with 61 GB of RAM | 3 min 45 s | 4 min 32 s | — |
| The same on an RTX 5090 limited to 24 GB, with 32 GB of RAM | 2 min 11 s | — | 5 min 31 s |

`quality`, `bits` and `min_bits` have no effect on EntroPack either.

After a change to other weights, the same seed gives another clip.
