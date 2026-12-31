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
| `upscaler` | wan2.2_latent_upscaler_v1_mamad8 | wan2.2_latent_upscaler_v3_mamad8 |
| `detail` | – | 0.3 |
| `light` | 1 | 0.3 |

At 1280×720, step 1 is then made at 640×368, steps 2 to 6 at 960×544.

- **`small_steps`** counts from the start of the clip: the second node makes steps 2 to 6. More: faster, and a little softer.
- **`scale`** 0.5 damages fine details if it is used for more than the first step. The node with more `small_steps` needs the larger `scale`.
- **With *Continue Clip***, set `scale` to 0.75: at 0.5 the place can change where the new seconds begin.
- **`light`** 1 after the first step: the clip has nearly the light of one made at full size. After most of the steps, with v3, 0.3 is enough. With a first or last picture, a clip before or a kept area it does nothing.

[All settings](../reference/settings.md#magi-2-home-small-steps)

## Which upscaler?

- **v1 after the first step:** the picture is still a blur, and v1 keeps its contrast.
- **v3 for the last enlargement,** when more than half of the steps are done: the picture is nearly finished, and v3 keeps its lines clean and its fine detail, such as fur. v2 is the one before it, a little softer.

[All three are ours](https://huggingface.co/Mamad8/Wan2.2-Latent-Upscaler) and stay in latent space: no decoding, no encoding. *Choose Quality* uses v1 and v3 the same way. The table compares the enlarging alone:

| `upscaler` | In latent space | Near to the real video ¹ | Time ² |
|---|---|---|---|
| wan2.2_latent_upscaler_v1_mamad8 | yes | 29.4 dB | 0.2 s |
| wan2.2_latent_upscaler_v3_mamad8 | yes | 33.2 dB | 1.9 s |
| wan2.2_latent_upscaler_v2_mamad8 | yes | 32.8 dB | 1.2 s |
| wan2.2_latent_resizer_fp16, by LBH | yes | 25.4 dB | — |
| picture upscaler (mamad8) | no | 34.3 dB | — |
| pixels | no | 34.0 dB | 5.4 s |

¹ Eight clips with fast movement, 1.33 times larger. More is better; the VAE alone reaches 36.2 dB. ² 5 seconds to 1280×720 on an RTX 5090. With `detail`, v1 runs too: 0.5 s more.

*pixels* comes closest to a clip made at full size, but takes longer and needs 9.9 GB of the card, v2 2.7 GB.

v2 and v3 need ComfyUI's own *Load VAE* with `wan2.2_vae.safetensors`. With another VAE, *Small Steps* takes pixels and says so in the report.
