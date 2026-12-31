Experimental. Makes the seconds between two clips, with the movement, light and sound of both. Without `next_video`, the clip becomes a loop. Takes the place of *Empty Latent*; *Decode* gives the finished clip.

- **`video`** (wire): the clip before, from *Load Video*, or the frames from *Decode*
- **`next_video`** (wire): the clip after. Empty: the new part leads back to the start of the first clip, a loop
- **`vae`** (wire): the Wan 2.2 VAE
- **`seconds`** (default 3): how long the new part is
- **`result`**: both clips and the new part, or only the new part. A loop is the clip and the new part
- **`next_seconds`** (advanced, default 1): how much of the next clip's start the model sees, picture and sound: so the new part ends in its movement
- **`memory_seconds`** (advanced, default 5): how much of the first clip's end the model sees at a smaller size, picture and sound
- **`memory_scale`** (advanced, default 0.5): the size at which it sees that. 0.5: half the width and height
- **`memory_noise`** (advanced, default 0): a little noise on the smaller pictures of `memory_seconds`, and on a single given picture. 0: none
- **`match_colors`** (advanced, default on): the new part begins with the brightness, contrast and colors of the first clip and ends with those of the next
- **`width`, `height`** (advanced, default 0): 0: as the first clip, at most 1280×720 in area. Both clips get this size
- **`frame_fit`** (advanced, default crop): for a clip of another shape. crop: fills the picture. pad: black bars. stretch: distorts it
- **`model_fps`** (advanced, default 0): frames per second that the model makes. 0: 12.5 or 25, whichever is nearer to the first clip's own. The finished clip keeps the first clip's own
- **`audio`, `next_audio`** (wire): the sound of a clip that comes as frames. Beside a video, it replaces the video's own
- **`fps`, `next_fps`** (advanced, default 12.5): for clips that come as frames
- **`batch_size`** (advanced, default 1): several new parts to choose from

In the prompt, say what happens in between: how the first clip's action ends and how the next one's begins.

Between two very different places, you may see where the new part begins and ends: a cut at its start, and other people in a crowd at its end.
