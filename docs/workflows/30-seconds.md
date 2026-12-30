# 30 seconds at 1280×720

[The main workflow](main.md) makes 30 seconds in one go. This one is set to 1280×720. **Experimental.**

**In *Templates*:** *MAGI-2 30 seconds at 1280x720*, or the file `magi2_home_30_seconds.json`

## Time

10 min 39 s on an RTX 5090 with 94 GB of RAM and an SSD at 12.2 GB/s. The run used the card's whole 32 GB and up to 84 GB of RAM. [Time estimate](time-estimate.md) calculates it for your PC.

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
| `small_steps`, `scale` | the two *Small Steps* | 1 and 0.5, then 6 and 0.75. `small_steps` counts from the start of the clip, so the node with 6 makes steps 2 to 6 |
| `method`, `first_step` | *Attention* | `mamad`, 2. `first_step` counts all steps, also the small ones |
| `strength_model`, `skip_layers` | *Load LoRA* | 0.8 and `0,1` |
| `steps` | *Sampler (Advanced)* | 8, with *euler* |
| `bits` | *Sampler (Advanced)* | `1.58*8`. `auto` takes 2 bits with a LoRA and reads more from the SSD. If you see coloured streaks, use `auto` |

## Harder cuts

If the cuts of your story come out as short dissolves, start the LoRA later. In one scene, these settings gave hard cuts and took 11 min 4 s:

| Setting | Node | Value |
|---|---|---|
| `steps`, `bits` | *Sampler (Advanced)* | 10, `1.58*10` |
| `first_step` | *Load LoRA* and *Attention* | 5 |
| `small_steps`, `scale` | the two *Small Steps* | 4 and 0.5, then 8 and 0.75 |

## Smaller first steps in other clips

For 5 seconds at 1280×720 there is a [ready workflow](720p.md#faster). In others, connect *MAGI-2 Home Small Steps* between *Load Model* and the sampler, and the Wan 2.2 VAE to its `vae`.

- **More small steps:** faster, and a little softer.
- **`scale` 0.5:** damages fine details. Use it for the first step only.
- **Two sizes:** connect the node twice, as in this workflow.
- **`upscaler`:** v1 after the first step, v2 when more than half of the steps are done. [Why](#the-upscaler)

[All settings](../reference/settings.md#magi-2-home-small-steps)

## The upscaler

*Small Steps* enlarges the unfinished clip, and MAGI-2 goes on from there. [Our two networks](https://huggingface.co/Mamad8/Wan2.2-Latent-Upscaler) do it without leaving latent space: no decoding, no encoding. *Download* fetches them.

The table compares the enlarging alone.

| `upscaler` | In latent space | Near to the real video ¹ | Time ² |
|---|---|---|---|
| wan2.2_latent_upscaler_v1_mamad8 | yes | 29.4 dB | 0.2 s |
| wan2.2_latent_upscaler_v2_mamad8 | yes | 32.8 dB | 1.2 s |
| wan2.2_latent_resizer_fp16, by LBH | yes | 25.4 dB | — |
| picture upscaler (mamad8) | no | 34.3 dB | — |
| pixels | no | 34.0 dB | 5.4 s |

¹ Eight clips with fast movement, 1.33 times larger. More is better; the VAE alone reaches 36.2 dB. ² 5 seconds to 1280×720 on an RTX 5090.

- **v1 after the first step:** the picture is still a blur, and v1 keeps its contrast.
- **v2 for the last enlargement:** the picture is nearly finished, and v2 keeps its lines clean.

The examples and *Choose Quality* are set that way, with `detail` 0.3 at the last enlargement. *pixels* comes closest to a clip made at full size, but takes longer and needs 9.9 GB of the card, v2 2.7 GB.

v2 needs ComfyUI's own *Load VAE* with `wan2.2_vae.safetensors`. With another VAE, *Small Steps* takes pixels and says so in the report.
