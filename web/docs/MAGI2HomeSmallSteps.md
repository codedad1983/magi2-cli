Makes the first steps at a smaller size, which is faster. Then the clip is enlarged and finished at its own size. Experimental.

In *Templates*: `magi2_home_small_steps.json`, 5 s at 1280×720, and `magi2_home_30_seconds.json`.

For two smaller sizes, connect the node twice.

- **`small_steps`** (default 4): how many steps are small, counted from the start of the clip, also in a second node. More: faster and a little softer. The last step always has the clip's own size. 0: none
- **`scale`** (default 0.75): width and height of the small steps, as a part of the clip's own. Smaller is faster, but below 0.75 fine details suffer
- **`vae`** (wire): `wan2.2_vae.safetensors`, from *Load VAE*. It enlarges the clip
- **`upscaler`** (default wan2.2_latent_upscaler_v1_mamad8.safetensors): what enlarges the clip. The files need no decoding: [wan2.2_latent_upscaler_v1_mamad8.safetensors](https://huggingface.co/Mamad8/Wan2.2-Latent-Upscaler) (60 MB, 0.2 s) gives the crisper picture. v3 (234 MB, 1.9 s) is meant for the last enlargement: it keeps straight lines straight, such as window bars, and fine detail such as fur. v2 (224 MB, 1.2 s) is the one before it, a little softer. Both need ComfyUI's own *Load VAE* with `wan2.2_vae.safetensors`. All three are ours, [wan2.2_latent_resizer_fp16.safetensors](https://huggingface.co/LBH-123-AI/Wan-latent-Resizer) (102 MB) is LBH's. Choose one, then press *Download*. pixels and *picture upscaler (mamad8)* decode the clip, enlarge it and encode it again: 5.4 s. All times are for 5 s of video at 1280×720 on an RTX 5090
- **`detail`** (default 0): how crisp the enlarged clip is, with v2 and v3. 0: as they make it. 1: as crisp as v1. 0.3 looks closest to a clip made at full size. Needs the file of v1 too, 0.4 s more
- **`light`** (default 0, advanced): how far light and colour go to what MAGI-2 has at this size. 0: as the upscaler makes them. 1: all the way. Higher: further. Best: 1 after the first step, 0.3 later with v2 or v3. With a first or last picture, a clip before or a kept area it does nothing.
- **`model`** (wire): from *Load Model*, *Load LoRA*, *Attention* or another *Small Steps*
