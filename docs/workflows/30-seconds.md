# 30 seconds at 1280×720

One clip of 30 seconds with sound, in one go and 8 steps: 10 min 39 s on an RTX 5090. **Experimental.** [The main workflow](main.md) does the same at a smaller size.

**In *Templates*:** *MAGI-2 30 seconds at 1280x720*, or the file `magi2_home_30_seconds.json`

## Steps

1. Open the workflow. If files are missing, press *Download* in *Load Model*.
2. Write your prompt in *Text Encode*, [shot by shot](../prompts.md#four-shots-in-30-seconds).
3. Press Run.

## Time

The 10 min 39 s are from Run to the finished MP4, with 94 GB of RAM and an SSD at 12.2 GB/s. The run used the card's whole 32 GB and up to 84 GB of RAM. [Time estimate](time-estimate.md) calculates it for your PC.

## What happens

The first steps decide what happens in the clip, the last ones add the detail.

| Steps | Size | Attention |
|---|---|---|
| 1 | 640×368 | full |
| 2 to 6 | 960×544 | [Mamad-Attn](attention.md#mamad-attn) |
| 7 and 8 | 1280×720 | Mamad-Attn |

## Settings that matter

| Setting | Node | What to do |
|---|---|---|
| `seconds` | *Empty Latent* | 30. Shorter is faster |
| `small_steps`, `scale` | the two *Small Steps* | 1 and 0.5, then 6 and 0.75. `small_steps` counts from the start of the clip, so the node with 6 makes steps 2 to 6. [More on this node](small-steps.md) |
| `method`, `first_step` | *Attention* | `mamad`, 2. `first_step` counts all steps, also the small ones |
| `strength_model`, `skip_layers` | *Load LoRA* | 0.8 and `0,1` |
| `steps` | *Sampler (Advanced)* | 8, with *euler* |
| `bits` | *Sampler (Advanced)* | `1.58*8`. `auto` takes 2 bits with a LoRA and reads more from the SSD. If you see colored streaks, use `auto` |

## Harder cuts

If the cuts of your story come out as short dissolves, start the LoRA later. In one scene, these settings gave hard cuts and took 11 min 4 s:

| Setting | Node | Value |
|---|---|---|
| `steps`, `bits` | *Sampler (Advanced)* | 10, `1.58*10` |
| `first_step` | *Load LoRA* and *Attention* | 5 |
| `small_steps`, `scale` | the two *Small Steps* | 4 and 0.5, then 8 and 0.75 |

## The upscaler

v1 after step 1, v3 after step 6. [Why, and all others compared](small-steps.md#which-upscaler)
