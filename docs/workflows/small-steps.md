# Large clips, faster

*Small Steps* makes the first steps at a smaller size, enlarges the unfinished clip, and MAGI-2 finishes it at full size. The clip gets a little softer. **Experimental.**

**Ready to run:** [1280×720](720p.md#faster), [from your picture](first-picture.md#faster-at-1280720), [with a person from your picture](references.md#a-person-at-1280720-8-steps), [30 seconds](30-seconds.md)

## In your own workflow

1. Put *MAGI-2 Home Small Steps* between *Load Model* and the sampler. *Load LoRA* and *Attention* can stand before it.
2. Connect *Load VAE* with `wan2.2_vae.safetensors` to its `vae`.
3. If the `upscaler` is missing, press *Download* in the node.
4. For a second small size, put another *Small Steps* behind the first.
5. Press Run.

## Settings that matter

The ready workflows use two nodes, for 8 steps:

| Setting | First node | Second node |
|---|---|---|
| `small_steps` | 1 | 6 |
| `scale` | 0.5 | 0.75 |
| `upscaler` | wan2.2_latent_upscaler_v4_mamad8 | wan2.2_latent_upscaler_v4_mamad8 |
| `light` | 1 | 0.3 |

At 1280×720, step 1 is then made at 640×368, steps 2 to 6 at 960×544.

- **`small_steps`** counts from the start of the clip: the second node makes steps 2 to 6. More: faster, and a little softer.
- **`scale`** 0.5 damages fine details if it is used for more than the first step. The node with more `small_steps` needs the larger `scale`.
- **With *Continue Clip***, set `scale` to 0.75: at 0.5 the place can change where the new seconds begin.
- **`light`** 1 after the first step: the clip has nearly the light of one made at full size. After most of the steps, 0.3 is enough. With a first or last picture, a clip before or a kept area it does nothing.

[All settings](../reference/settings.md#magi-2-home-small-steps)

## Which upscaler?

`wan2.2_latent_upscaler_v4_mamad8` for every enlargement. *Download* in the node fetches it (234 MB). [It is ours](https://huggingface.co/Mamad8/Wan2.2-Latent-Upscaler) and stays in latent space: no decoding, no encoding.

It enlarges the clip between two steps, and the steps after it draw the detail. For a finished clip, take [*Improve Clip*](improve.md) or the [*Refiner*](refiner.md).

| `upscaler` | In latent space | Near to the real video ¹ | Sharpness ² | Time ³ |
|---|---|---|---|---|
| wan2.2_latent_upscaler_v4_mamad8 | yes | 32.8 dB | 0.98 to 1.00 | 2.4 s |
| picture upscaler (mamad8) | no | 34.3 dB | — | — |
| pixels | no | 34.0 dB | 0.84 | 5.4 s |

¹ Eight clips with fast movement, 1.33 times larger. More is better; the VAE alone reaches 36.2 dB. ² 1: as sharp as the real video. ³ 5 seconds to 1280×720 on an RTX 5090.

*picture upscaler (mamad8)* and *pixels* need no file, but they decode the clip and encode it again. *pixels* needs 9.9 GB of the card for it.

v4 needs ComfyUI's own *Load VAE* with `wan2.2_vae.safetensors`. With another VAE, *Small Steps* takes pixels and says so in the report.

**A saved workflow with v1, v2 or v3** makes the same clip as before. If you don't have its file, v4 takes its place.
