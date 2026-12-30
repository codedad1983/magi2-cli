Makes new speech and noises for a finished video. The model sees a small copy of the pictures; the old sound is not used. Connect `audio` to *Create Video*, with the video's own pictures and frame rate, or to *Preview Audio*.

- **`model`** (wire): from *Load Model*, also through *Load LoRA*
- **`positive`** (wire): from *Text Encode*: what one sees and hears, spoken words in quotation marks. Several prompts give one track each
- **`vae`** (wire): `wan2.2_vae.safetensors`, for reading the pictures
- **`video`** (wire): from *Load Video*, or `images` from *Decode*
- **`seed`**: another number gives another sound
- **`steps`** (default 16): more take longer
- **`ref_latents`** (wire): from *Encode References*, for a voice of your choice
- **`fps`** (default 12.5): only for a video that comes as pictures. Connect `fps` of *Decode*
- **`longest_side`** (advanced, default 448): size of the pictures that the model sees. Lower needs less memory
- **`model_fps`** (advanced, default 12.5): how many pictures per second it sees. 25 is for fast action and takes longer
- **`quality`** (advanced, default balanced): as in *Sampler*
