Size, length and number of clips, for our samplers and ComfyUI's own. It can also take a first picture, a last picture and a sound of your own.

- **`shape`, `size`**: fill in `width` and `height`. *custom*: numbers of your own. *as first_frame*, once a picture is connected there: its shape
- **`width`, `height`** (default 896, 512): the size, in steps of 16. *Time Estimate* shows what a size costs
- **`seconds`** (default 5): the length, rounded up to the next one possible. 0: one still picture, without sound. Over 30, clips show coloured stains: longer films are made with *Scenes*
- **`frames`** (advanced, default 0): the clip gets exactly this many frames, and `seconds` does not count. 0: `seconds` counts. 1: one still picture. Our *Decode* cuts to this number, ComfyUI's *VAE Decode* does not. With a first and a last picture, the clip can end up to three frames before the last one
- **`fps`** (default 12.5): frames per second. The model was made for 12.5 and 25. More take longer
- **`batch_size`** (advanced, default 1): several clips: one prompt with `seed`, `seed` + 1 and so on, or one prompt per clip. With `cfg` 1 and the samplers euler, uni_pc, res_multistep or dpmpp_2m they share the reading from the SSD; with others they are computed one after the other. Each further clip takes 2.84 GB of the card's memory at 896×512. What doesn't fit runs in the next round. All clips get the same picture and sound
- **`first_frame`** (wire): the clip starts with this picture. The contrast can come out harder than from text alone, and in a crowd, a similar person can appear twice
- **`last_frame`** (wire): the clip ends just before this picture, so another clip can start from it. Experimental: the model was not made for it. It works better together with `first_frame`
- **`frame_fit`** (advanced, default crop): a picture of another shape: crop, pad or stretch
- **`guide_audio`** (wire): this is the clip's sound, and the model makes a video with it. If it is shorter than the clip, the model goes on from there. For a voice to imitate, use *Reference*
- **`vae`** (wire): the Wan 2.2 VAE, needed for the pictures

Clips that are computed together are as good as alone, but not the same: they share the choice of the experts that get more bits. Clips that don't fit on the card together are computed one after the other and are the same as alone.

To change an earlier clip, connect its latent to the sampler and lower `denoise`.
