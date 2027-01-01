Continues a clip with its movement, light and voice. Takes the place of *Empty Latent*. *Decode* gives the old and the new part as one clip.

- **`video`** (wire): the clip to continue: from *Load Video*, or the frames from *Decode*
- **`vae`** (wire): the Wan 2.2 VAE
- **`seconds`** (default 5): how much to add
- **`seen_seconds`** (advanced, default 1): how many seconds of the clip the model sees at full size beside the new part. 1: movement goes on at the same speed. 0: only the last picture; with `where` at *before*, its first 8 frames. More takes longer
- **`width`, `height`** (advanced, default 0): 0: as the clip, at most 1280×720 in area. The old part gets this size too
- **`model_fps`** (advanced, default 0): frames per second that the model makes. 0: 12.5 or 25, whichever is nearer to the clip's own. The finished clip keeps its own
- **`frame_fit`** (advanced, default crop): if the new size has another shape: crop, pad or stretch
- **`batch_size`** (advanced, default 1): several continuations to choose from
- **`match_colors`** (advanced, default on): gives the new part the brightness, contrast and colors of the old one, so that nothing jumps where they meet
- **`memory_seconds`** (advanced, default 5): how many more seconds of the clip the model hears, so that a voice changes less. `memory_scale` says whether it also sees them. 0: none. More takes longer
- **`memory_scale`** (advanced, default 0.5): how large it sees those seconds. 0.05: it only hears them. 0.5: half the width and height, for people or things that come back after a while
- **`audio`** (wire): the sound of a clip that comes as frames. Beside a video, it replaces the video's own
- **`fps`** (advanced, default 12.5): only for a clip that comes as frames
- **`memory_noise`** (advanced, default 0): a little noise on the smaller pictures of `memory_seconds`, and on a single given picture. 0: none
- **`memory_until`** (advanced, default 0.5): the part of the steps in which the model sees the clip at the smaller size. 0.5: the first half, which decides movement and light. In all steps (1) it copies texture from the small pictures, and patterns appear
- **`match_detail`** (advanced, default 1): keeps fine detail as strong as in the old one, so that no pattern appears where they meet. 0: off
- **`where`** (default after): *after*: what happens next. *before*: what happened until then. The new part then comes in front and ends in the clip's first picture; `memory_seconds` and `seen_seconds` count from the clip's start

In the prompt, say what happens next, or, with *before*, what happened until then.
