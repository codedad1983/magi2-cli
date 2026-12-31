Experimental. Gives a finished clip another shape, such as 9:16 for phones: MAGI-2 paints what is missing around it. Example: *MAGI-2 Make a clip tall, square or wide* in *Templates*. Connect `latent` to *Sampler*. In the prompt, describe the whole picture, also what is outside the clip.

- **`video`** (wire): the clip, from *Load Video* or *Decode*
- **`vae`** (wire): the Wan 2.2 VAE
- **`shape`** (default 9:16): width to height of the new clip
- **`size`** (default as the clip): as many pixels as now, so the clip gets smaller in the picture. *the clip keeps its size*: the picture grows around it, which takes longer
- **`zoom`** (default 1): 1 shows the whole clip. Higher: it is larger, its sides are cut off, and less is painted
- **`place`** (default middle): where the clip lies in the new picture
- **`follow`** (wire): with a `zoom` above 1, what stays in the picture where the sides are cut off. One mask for the whole clip, or one for each frame
- **`strength`** (advanced, default 0.9): how freely the new part is painted. Lower: closer to the clip's blurred edges, from which it begins. 1: from the prompt and the clip alone
- **`sound`** (advanced, default keep): keep gives the clip's own sound back unchanged; a silent clip stays silent. new makes one from the prompt
- **`soft_edge`** (advanced, default 32): pixels inside the clip's edge in which old and new blend
- **`move_x`**, **`move_y`** (advanced): pixels by which the clip moves from its place, to the right and down
- **`width`**, **`height`** (advanced): your own size instead of `size`. With both, `shape` has no effect
- **`batch_size`** (advanced): several versions to choose from
- **`audio`** (wire), **`fps`** (advanced): for a clip that comes as frames

Leave the sampler's `denoise` at 1: the strength travels along.
