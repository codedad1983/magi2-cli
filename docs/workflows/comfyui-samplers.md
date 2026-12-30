# ComfyUI's own samplers

For workflows built on *KSampler*, *SamplerCustomAdvanced* or other sampler nodes.

**Files:** `magi2_home_ksampler.json` with *KSampler*, `magi2_home_custom_sampler.json` with *SamplerCustomAdvanced*

## Steps

Both workflows are ready to run. In your own:

1. Connect *MAGI-2 Home Load Model* to *MAGI-2 Home for KSampler*.
2. Connect its `MODEL` to your sampler, and its `CLIP` to *CLIP Text Encode*.
3. Make the latent with *MAGI-2 Home Empty Latent*.
4. In *KSampler*, choose *euler*, *simple*, 16 steps and `cfg` 1.
5. Decode with *MAGI-2 Home Decode*. Or use *Separate AV Latent*, *VAE Decode* and *VAE Decode Audio*, the last one with `audio_vae`.

*MAGI-2 Home Sampler (Advanced)* also has the inputs of *KSampler (Advanced)*, takes your own `noise`, `sampler` and `sigmas`, and gives a [report](../reference/report.md).

## Settings that matter

| Setting | Node | What to do |
|---|---|---|
| `sampler_name` | your sampler | *euler* is the model's own. *heun* and others that ask twice per step take twice as long |
| `cfg` | your sampler | 1. Any other value doubles the time and uses the negative prompt |
| `quality` | *for KSampler* | Bits per weight, as in [our sampler](../reference/settings.md#magi-2-home-sampler) |

## Time

With *euler*, as for [text to video](text-to-video.md#time).

## Problems

- **The seed gives another clip than *MAGI-2 Home Sampler*.** ComfyUI makes the noise in another way. Both are right.
- **The clip stands still at the end.** *VAE Decode* keeps two frames that *MAGI-2 Home Decode* removes.
- **Noise stays in the clip.** *dpm_fast* and *dpm_adaptive* are not made for this kind of model. Choose *euler*.
