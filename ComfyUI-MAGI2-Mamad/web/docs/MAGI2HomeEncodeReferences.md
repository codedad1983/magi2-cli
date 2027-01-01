Prepares the references for the sampler. Connect `ref_latents` to one of our samplers or to *for KSampler*, and the same references to *Text Encode*. What was encoded before is not encoded again, also after a restart: `keep` in *Text Encode* switches that off. Experimental.

For reference videos, set `video_scale` to 0.5, as in our examples: it is faster.

- **`references`** (wire): from *References*, or from the last *Reference*
- **`vae`** (wire): the Wan 2.2 VAE, from *Load VAE*
- **`video_scale`** (default 1): the size of reference videos. 1: at most 896×512 pixels in area. 0.5: a quarter of the area, so faster steps and less detail
- **`image_scale`** (default 1): the size of reference pictures. 1: about 1 megapixel. 0.5: a quarter of the area, so faster steps and less detail
- **`longest_side`** (advanced, default 0): the most pixels on the long side. 0: no limit
- **`video_fps`** (advanced, default 12.5): frames taken from each second of a video. MAGI-2 was made for 12.5; other values work only with our samplers. Fewer: faster, but quick movements get lost
- **`image_fit`** (advanced, default pad): how a picture gets one of the model's 14 shapes. pad: black around it, as in Sand.ai's code. crop: cuts off what is too much. stretch: distorts it
- **`loudest`** (advanced, default -31): louder reference sounds are turned down to this mean, in dB. 0: never. -31 is Sand.ai's value
- **`detail`** (default all): *leave out what looks alike* leaves out smooth areas, black borders and what a video repeats, for shorter steps. Sounds stay whole
- **`leave_out`** (advanced, default 0.5): the most that `detail` leaves out, as a share of each picture and video. Where less looks alike, less goes
- **`pictures_after`** (advanced, default 0.1): the part of the steps before the model sees the reference pictures. 0.1: it sees them in every step of 8 but the first, so that the clip doesn't begin with one of them for a moment. 0: from the first step on, as in workflows from before 2.9.1. Reference videos and sounds are there in every step
