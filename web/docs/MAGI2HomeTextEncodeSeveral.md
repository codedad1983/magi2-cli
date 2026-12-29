One box per clip. The clips are computed together and share the reading from the SSD.

Connect `batch_size` to *Empty Latent*, so that every prompt gets its clip.

- **`text_encoder`**: the Qwen3.5-27B file
- **`prompts`** (default 2): how many boxes there are, 2 to 16
- **`prompt_1`, `prompt_2` …**: what happens in clip 1, clip 2 and so on. A text from another node can be connected
- **`references`** (wire): the same for all clips, see *Reference*

For one prompt with several seeds, use *Text Encode* and set `batch_size` in *Empty Latent*.
