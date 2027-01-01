Makes the first steps at a smaller size, which is faster. Then the clip is enlarged and finished at its own size. Experimental.

In *Templates*: `magi2_home_small_steps.json`, 5 s at 1280×720, and `magi2_home_30_seconds.json`.

For two smaller sizes, connect the node twice.

- **`small_steps`** (default 4): how many steps are small, counted from the start of the clip, also in a second node. More: faster and a little softer. The last step always has the clip's own size. 0: none
- **`scale`** (default 0.75): width and height of the small steps, as a part of the clip's own. Smaller is faster, but below 0.75 fine details suffer
- **`vae`** (wire): `wan2.2_vae.safetensors`, from *Load VAE*. It enlarges the clip
- **`upscaler`** (default wan2.2_latent_upscaler_v4_mamad8.safetensors): what enlarges the clip. [wan2.2_latent_upscaler_v4_mamad8.safetensors](https://huggingface.co/Mamad8/Wan2.2-Latent-Upscaler) is ours and needs no decoding: 2.4 s. It needs ComfyUI's own *Load VAE* with `wan2.2_vae.safetensors`. If it is missing, press *Download* (234 MB). pixels and *picture upscaler (mamad8)* need no file, but decode the clip and encode it again: 5.4 s. Both times are for 5 s of video at 1280×720 on an RTX 5090. Older files that are on your PC stand at the end of the list
- **`detail`** (default 0, advanced): for older workflows with v2 or v3: how much of v1, our first upscaler, is mixed in. It is crisper, but lines get less clean. 0: nothing. v4 does not need it. Needs the file of v1 too
- **`light`** (default 0, advanced): how far light and colour go to what MAGI-2 has at this size. 0: as the upscaler makes them. 1: all the way. Higher: further. Best: 1 after the first step, 0.3 later. With a first or last picture, a clip before or a kept area it does nothing.
- **`model`** (wire): from *Load Model*, *Load LoRA*, *Attention* or another *Small Steps*
