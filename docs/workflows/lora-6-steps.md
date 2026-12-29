# 6 steps with Alissonerdx's LoRA

This LoRA by Alissonerdx (work in progress) lets MAGI-2 finish in 6 steps instead of 16. It is a fast preview, not equal to 16 steps: shadows get darker, and some clips fail.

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

At 1280×720 use 6 steps, too, and leave out layers 0, 1, 38 and 39. In our test scene, both clips with 4 steps failed: a person appeared twice, a cake smeared. With the whole LoRA, a man's head disappeared for more than a second. 4 steps also failed in a crowd at 896×512.

In this scene, a street market, all four 6-step clips with the LoRA's layers 0 and 1 failed. Of the four without them, three are right; in one, a man in the background is see-through. It is one scene, not a general rule.

## Time

An RTX 5090 with 24 GB in use, 32 GB of RAM and an SSD at 3.5 GB/s took 3 min 45 s for 5 seconds at 896×512; 16 steps took 6 min 56 s. [Four prompts in one run](several-clips.md) took 1 min 10 s per clip. [Time estimate](time-estimate.md) calculates it for your PC.

## What we saw

Crowds are the weak spot. Three of four clips made in one run came out right: a moose, a chess game and a fox. In the fourth, a crowded station, a second man wore the same suit. We judged the picture of these four, not the sound. Of three other clips of the station, one came out right, one was too dark, and in one the woman never waved. A fast dance failed. [Results](../results.md#what-was-judged)

## Other LoRAs

*MAGI-2 Home Load LoRA* takes LoRAs made for MAGI-2. Put several in a row to combine them. The weights file is not changed. For ComfyUI's *KSampler*, use *MAGI-2 Home Load LoRA (KSampler)*.

## What goes wrong most often

- **Too much black, or people change.** Lower `strength_model`.
- **A person appears twice in a crowd.** Try another seed, or 16 steps without the LoRA.
- **Several clips in one run stop before the first step,** for example with "not enough values to unpack". This is a fault in version 2.1.0. Update to 2.1.1: run `git pull` in `custom_nodes/ComfyUI-MAGI2-Mamad` and restart ComfyUI.
- **"… is not a LoRA for MAGI-2"** The file was made for another model.
