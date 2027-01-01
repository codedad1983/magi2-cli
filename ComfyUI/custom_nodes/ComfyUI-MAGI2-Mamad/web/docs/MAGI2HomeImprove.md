Experimental. Gives a finished clip cleaner detail, also one from another model, and enlarges it if you like. Or changes only a painted area. Connect `latent` to *Sampler*, and describe the clip in the prompt as it should be.

- **`video`** (wire): the clip, from *Load Video* or *Decode*
- **`vae`** (wire): the Wan 2.2 VAE
- **`strength`** (default 0.35): how much is made again. Less stays closer to the clip, more repairs more. For something new in an area: 0.7 to 0.9
- **`size`** (default as it is): a larger size gives more detail and takes longer. Other shapes than 16:9 keep theirs and get the same number of pixels
- **`sound`** (default keep): keep gives the clip's own sound back unchanged; a silent clip stays silent. new makes one from the prompt
- **`area`** (wire): only this area is made again, everything else stays as it is. One mask for the whole clip, or one for each frame
- **Paint the area** (button): takes the frame at which the clip stands in *Load Video* and opens ComfyUI's mask editor. Save there, and the area is connected
- **`soft_edge`** (advanced, default 32): pixels around the area in which new and old blend
- **`width`**, **`height`** (advanced): your own size instead of `size`
- **`batch_size`** (advanced): several versions to choose from
- **`audio`** (wire), **`fps`** (advanced): for a clip that comes as frames

Leave the sampler's `denoise` at 1: the strength travels along, and the sampler makes that share of its steps, at least 4. A `denoise` below 1 replaces the strength. ComfyUI's own *KSampler* doesn't know the strength: type it there as `denoise`.
