Makes the first steps at a smaller size, which is faster. Then the clip is enlarged and finished at its own size. Experimental. Examples: `magi2_home_small_steps.json`, 5 seconds at 1280×720, and `magi2_home_30_seconds.json`.

For two smaller sizes, connect the node twice.

- **`small_steps`** (default 4): how many steps are small, counted from the start of the clip, also in a second node. More: faster and a little softer. The last step always has the clip's own size. 0: none
- **`scale`** (default 0.75): width and height of the small steps, as a part of the clip's own. In our test, 0.5 damaged fine details
- **`vae`** (wire): `wan2.2_vae.safetensors`, from *Load VAE*. It enlarges the clip
- **`upscaler`** (default pixels): pixels enlarges the clip through the VAE and gives the cleanest picture. [wan2.2_latent_resizer_fp16.safetensors](https://huggingface.co/LBH-123-AI/Wan-latent-Resizer), 102 MB, in `models/latent_upscale_models`, does it directly in the latents: saves 6 s for 5 s of video at 1280×720, but blurs the borders of people who move
- **`model`** (wire): from *Load Model*, *Load LoRA*, *Attention* or another *Small Steps*
