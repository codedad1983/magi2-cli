# 8 steps with Alissonerdx's LoRA

Half the steps: 1 min 24 s instead of 2 min 4 s on an RTX 5090. 16 steps without the LoRA give the better picture.

**File:** `magi2_home_lora_8_steps.json`

## Steps

1. Open the workflow and press *Download* in *Load Model*. The LoRA (184 MB) is already ticked.
2. Press Run.

By hand: put [magi2_dmd2_v3_4-6step_WIP_g0042.safetensors](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/362e27c6d2750dec5cdbe06752180253da6315e7/loras/magi2_dmd2_v3_4-6step_WIP_g0042.safetensors) into `models/loras`.

In a workflow of your own, *MAGI-2 Home Load LoRA* goes between *Load Model* and the sampler.

## Settings that matter

| Setting | Node | What to do |
|---|---|---|
| `strength_model` | *Load LoRA* | 0.8. If the picture gets too dark or people change, lower it |
| `skip_layers` | *Load LoRA* | `0,1`: these layers of the model stay unchanged |
| `steps` | *Sampler* | 8, with *euler*. With fewer, movement and detail suffer |
| `min_bits` | *Load Model*, advanced | `auto` gives every expert at least 2 bits; with 1, coloured streaks lay over the people. If you type `bits` yourself, set it to 2 |

## Time

5 seconds on an RTX 5090, SSD at 10.2 GB/s:

| Card memory | RAM | Size | Time |
|---|---|---|---|
| 32 GB | 60 GB | 896×512 | 1 min 24 s |
| limited to 16 GB | 32 GB | 640×368 | 1 min 43 s |
| limited to 12 GB | 32 GB | 640×368 | 1 min 46 s |
| limited to 8 GB | 32 GB | 640×368 | 1 min 54 s |

[Time estimate](time-estimate.md) calculates it for your PC.

[Several clips in one run](several-clips.md) share the reading from the SSD and take less time each.

## Start the LoRA later

The first steps decide what happens in the clip. With `first_step` 4 or 5 in *Load LoRA*, the model makes them without the LoRA. In one scene of 30 seconds, this brought more detail in the same time.

`last_step` ends a LoRA early, so two can take turns: one with strength 0.4 up to step 3, the next with 0.8 from step 4.

## Other LoRAs

*Load LoRA* takes every LoRA made for MAGI-2, without converting it. Put several nodes in a row to combine them. For ComfyUI's *KSampler*, use *MAGI-2 Home Load LoRA (KSampler)*.

Alissonerdx's newer v4, `magi2_dmd2_v4_4-6step_WIP_g0120`, makes darker clips than v3. The [current v3](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/tree/main/loras), 113 MB, has the same name as ours and lacks layers 0, 1, 38 and 39.

## Problems

- **A person appears twice in a crowd, or a fast turn breaks.** Try another seed, or 16 steps without the LoRA.
- **"… is not a LoRA for MAGI-2"** The file was made for another model.
