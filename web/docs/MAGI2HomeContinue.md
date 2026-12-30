Continues a clip with its movement, light and voice. Takes the place of *Empty Latent*. *Decode* gives the old and the new part as one clip.

- **`video`** (wire): the clip to continue: from *Load Video*, or the frames from *Decode*
- **`vae`** (wire): the Wan 2.2 VAE
- **`seconds`** (default 5): how much to add
- **`seen_seconds`** (advanced, default 0): how much of the clip's end the model sees at full size. 0: only the last picture. More takes longer and lets contrast rise in the new part
- **`width`, `height`** (advanced, default 0): 0: as the clip, at most 1280×720 in area. The old part gets this size too
- **`model_fps`** (advanced, default 0): frames per second that the model makes. 0: 12.5 or 25, whichever is nearer to the clip's own. The finished clip keeps its own
- **`frame_fit`** (advanced, default crop): if the new size has another shape: crop, pad or stretch
- **`batch_size`** (advanced, default 1): several continuations to choose from
- **`match_colors`** (advanced, default on): gives the new part the brightness, contrast and colours of the old one, so that nothing jumps where they meet
- **`memory_seconds`** (advanced, default 5): how much of the clip the model sees at a smaller size, picture and sound: so movement, voice, light and sharpness go on. More takes longer
- **`memory_scale`** (advanced, default 0.5): the size at which it sees them
- **`audio`** (wire): the sound of a clip that comes as frames. Beside a video, it replaces the video's own
- **`fps`** (advanced, default 12.5): only for a clip that comes as frames
- **`memory_noise`** (advanced, default 0.08): a little noise on what the model sees of the old clip, so that brightness and contrast don't climb in the new part. 0: none

In the prompt, say what happens next.
