Experimental. Makes a few seconds of a finished clip again. Everything before and after them stays as it is, picture and sound. Takes the place of *Empty Latent*. *Decode* gives the whole clip with the new part in it.

- **`video`** (wire): the clip: from *Load Video*, or the frames from *Decode*
- **`vae`** (wire): the Wan 2.2 VAE
- **`from`, `to`** (default 2 and 3.5): the seconds between which the clip changes. Type them, or drag the two handles below the clip; drag between them to move the whole part. `to` at 0: up to the end. The model makes four frames at a time, so the new part can end up to three frames later; the report says when
- **`change`** (default picture and sound): what is made again: both, the picture, or the sound. The other one stays
- **`seen_seconds`** (advanced, default 3): how much of the clip the model sees before and after the new part. More takes longer
- **`width`, `height`** (advanced, default 0): the size at which the new part is made. 0: as the clip, at most 1280×720 in area. The finished clip keeps its own
- **`model_fps`** (advanced, default 0): frames per second that the model makes. 0: as the clip, at most 32. The nearest that divides the clip's own is taken, and the finished clip keeps its own
- **`batch_size`** (advanced, default 1): several versions to choose from
- **`match_colors`** (advanced, default on): gives the new part the brightness, contrast and colors of the clip around it
- **`audio`** (wire): the sound of a clip that comes as frames. Beside a video, it replaces the video's own
- **`fps`** (advanced, default 12.5): only for a clip that comes as frames

In the prompt, describe the clip as it shall be: the people and the place as they look, and what happens in the new part. `denoise` below 1 in the sampler keeps something of the old part.
