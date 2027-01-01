Makes new speech and noises for a finished video. The model sees a small copy of the pictures. With strength below 1 it begins from the old sound. Connect `audio` to *Create Video*, with the video's own pictures and frame rate, or to *Preview Audio*.

- **`model`** (wire): from *Load Model*, also through *Load LoRA*
- **`positive`** (wire): from *Text Encode*: what one sees and hears, spoken words in quotation marks. Several prompts give one track each
- **`vae`** (wire): `wan2.2_vae.safetensors`, for reading the pictures
- **`video`** (wire): from *Load Video*, or `images` from *Decode*
- **`seed`**: another number gives another sound
- **`steps`** (default 16): more take longer
- **`ref_latents`** (wire): from *Encode References*, for a voice of your choice
- **`fps`** (default 12.5): only for a video that comes as frames. Connect `fps` of *Decode*
- **`longest_side`** (advanced, default 448): the longer side, in pixels, of the pictures that the model sees. Lower needs less memory
- **`model_fps`** (advanced, default 12.5): frames per second that it sees. 25: for fast action, takes longer
- **`quality`** (advanced, default balanced): as in *Sampler*
- **`strength`** (default 1): how much of the sound is made again. 1: everything, without the old sound. To keep the words and their timing, try 0.6
- **`old_sound`** (wire): for `strength` below 1, the sound to begin from: `samples` of the sampler, or an audio. Not needed if the video has its sound inside
