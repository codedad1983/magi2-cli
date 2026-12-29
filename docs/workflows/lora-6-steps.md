# 6 steps with a LoRA

Alissonerdx's LoRA (work in progress) lets MAGI-2 finish in 6 steps instead of 16. It is a fast preview, not equal to 16 steps: shadows get darker, and some clips fail.

**File:** `magi2_home_lora_6_steps.json`

## Steps

1. Download `magi2_dmd2_v3_4-6step_WIP_g0042.safetensors` from [Alissonerdx's page](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/tree/main/loras) into `models/loras`.
2. Open the workflow. In *MAGI-2 Home Load LoRA*, check the two settings below.
3. Press Run.

## Settings that matter

| Setting | Node | What to do |
|---|---|---|
| `strength_model` | *Load LoRA* | 1 |
| `skip_layers` | *Load LoRA* | `0,1,38,39`: the LoRA then leaves these layers of the model unchanged. Alissonerdx's file of 29 December, 113 MB, already lacks them; the older one, 184 MB, needs them skipped |
| `steps` | *Sampler* | 6, with *euler* |
| `min_bits` | *Load Model*, advanced | Leave it at `auto`: every expert then gets at least 2 bits. With 1 bit, coloured streaks lay over the people. If you type `bits` yourself, set it to 2: `auto` does not change your bits |

Do not go down to 4 steps: they fail in a crowd.

## Time

[Time estimate](time-estimate.md) calculates it for your PC.

## What we saw

A calm chess scene came out right. Of three clips of a crowded station, one came out right, one was too dark, and in one the woman never waved. A fast dance failed. [Results](../results.md#what-was-judged)

## Other LoRAs

*MAGI-2 Home Load LoRA* takes LoRAs made for MAGI-2. Put several in a row to combine them. The weights file is not changed. For ComfyUI's *KSampler*, use *MAGI-2 Home Load LoRA (KSampler)*.

## What goes wrong most often

- **Too much black, or people change.** Lower `strength_model`.
- **A person appears twice in a crowd.** Try another seed, or 16 steps without the LoRA.
- **"… is not a LoRA for MAGI-2"** The file was made for another model.
