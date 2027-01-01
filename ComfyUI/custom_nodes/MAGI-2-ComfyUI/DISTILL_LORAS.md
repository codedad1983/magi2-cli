# Optional DMD2 LoRA

**Without a LoRA we suggest 16 steps, or 8 for half the time,** see [the settings](README.md#8-steps-without-a-dmd-lora-recommended). With this LoRA use 8 steps; the rest stays the same: `unipc2_bh2_logsnr` and `magi2_shifted`. It is optional and still in training. It helps most with EntroPack 1.7b in very short clips: at 1 second and 8 steps without it, things that move fast can melt.

> **With fewer than 8 steps, use `euler` or `unipc2_bh2_shifted`.** With 4 steps, `unipc2_bh2_logsnr` caused ghosting (doubled or smeared arms, legs and bodies) in our 720p fight scene; the other two did not. The LoRA was trained on the model's own schedule, the one these two use.

A distillation LoRA (DMD2) for MAGI-2, trained with [LatentFlow](https://github.com/alisson-anjos/LatentFlow). It works for text, picture and reference to video. It is still in training.

**File: [`magi2_dmd2_v3_4-6step_WIP_g0042.safetensors`](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/loras/magi2_dmd2_v3_4-6step_WIP_g0042.safetensors)** (109 MB). This is the recommended one.

**Experimental: [`magi2_dmd2_v4_4-6step_WIP_g0120.safetensors`](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/loras/magi2_dmd2_v4_4-6step_WIP_g0120.safetensors)** (230 MB), see [v4](#v4-experimental).

## Settings

| Setting | Value |
| --- | --- |
| Strength | 1.0 |
| Steps | **8**, or 6 to save time. **Do not use 4** |
| Sampler, scheduler | `unipc2_bh2_logsnr`, `magi2_shifted`. With 6 steps: `euler` or `unipc2_bh2_shifted` |
| Video shift, audio shift | 7, 3 |
| Model | QTIP 2-bit or W4A8. QTIP-1.5-Mix with 8 steps. The ternary version can show coloured bands |

## How to use it

1. Put the file in `ComfyUI/models/loras`. A subfolder is fine: then choose the file once in *MAGI-2 · Load LoRA*.

   ```bash
   hf download Alissonerdx/MAGI-2-ComfyUI loras/magi2_dmd2_v3_4-6step_WIP_g0042.safetensors --local-dir ComfyUI/models
   ```

2. Open [`t2v_dmd2_6step_clean.json`](https://github.com/alisson-anjos/MAGI-2-ComfyUI/blob/main/examples/t2v_dmd2_6step_clean.json) and press Run.

In your own workflow, put *MAGI-2 · Load LoRA* between *MAGI-2 · Load Model* and *MAGI-2 · Sampler*, and set 8 steps.

## v4 (experimental)

We still have to test whether v4 is better than v3. Until then, use v3, and try v4 if you want to help us compare.

- It was trained for longer than v3, also at 896×512 and 1280×720.
- Layers 0, 1, 38 and 39, which caused the coloured stains, are not in the file.
- In our first three comparisons at 640×352, the movement was almost the same as with v3, and the picture was darker with less colour.
- Use the same settings as v3: strength 1.0, 8 steps.

```bash
hf download Alissonerdx/MAGI-2-ComfyUI loras/magi2_dmd2_v4_4-6step_WIP_g0120.safetensors --local-dir ComfyUI/models
```

To compare them, make the same video twice, with the same prompt and seed, and change only the LoRA.

## Sigmas used in training

v3 and v4 were trained with Euler steps, video shift 7 and audio shift 3. Each training iteration used 4 or 6 steps: 60% and 40% of the time for v3, 55% and 45% for v4.

| Steps | Video sigmas | Audio sigmas |
| --- | --- | --- |
| **6** | `1.0, 0.9722, 0.9333, 0.8750, 0.7778, 0.5833, 0.0` | `1.0, 0.9375, 0.8571, 0.7500, 0.6000, 0.3750, 0.0` |
| 4 | `1.0, 0.9545, 0.8750, 0.7000, 0.0` | `1.0, 0.9000, 0.7500, 0.5000, 0.0` |

`euler` with `magi2_shifted` and shifts 7 and 3 gives exactly these values, so you do not have to type them. Other samplers and sigmas work, but the LoRA was not trained for them. It was not trained for 8 steps either: they add detail in our tests.

## Why not 4 steps

With 4 steps, fast movement leaves ghosts, and a person can appear twice.

<p align="center">
  <video controls playsinline preload="metadata" width="95%" src="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/granny_4_vs_6_steps_720p.mp4"></video><br />
  <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/granny_4_vs_6_steps_720p.mp4">1280×720, RTX 5090, QTIP 2-bit: 4 steps against 6 steps</a>
</p>

## If something looks wrong

| What you see | Why | What to do |
| --- | --- | --- |
| Ghosts, or a person appears twice | Too few steps for fast movement | Use 8 steps |
| Coloured stains, or a mosaic along the edges | The LoRA in layers 0, 1, 38 and 39. The first g0042 file (176 MB) still has them | Download the file again, or update the nodes and keep `skip_layers` at `auto` |
| Dark picture with little colour, using v4 | v4 gives darker pictures than v3 in our first tests | Use v3 |
| Coloured bands | The ternary model together with the LoRA | Use QTIP 2-bit, or run ternary with 8 steps or more and no LoRA |
| Less detail than expected | 6 steps | Use 8 steps, or 16 without the LoRA |

`skip_layers` is an option of *MAGI-2 · Load LoRA*. `auto` leaves the four layers out for the v3 and v4 files, and `none` uses every layer.

## Good to know

- The file name says "4-6step" because that is what it was trained for. Use 6 or more.
- Keep `strength` at 1.0. At 2.0 with 4 steps, colours spread over walls, floors and clothes in our tests.
- All workflows use UniPC2 with 8 steps. More steps can give more detail and take longer.
