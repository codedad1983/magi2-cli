Several prompts, one clip for each. The clips are computed together and share the reading from the SSD.

Every prompt gets its clip, also if `batch_size` in *Empty Latent* is 1.

- **`text_encoder`**: the Qwen3.5-27B file
- **`prompt_1`, `prompt_2` …**: what happens in clip 1, clip 2 and so on. A text from another node can be connected
- **Add prompt**: another box, up to 32. The × removes one
- **A whole list**: paste it into a box, or drop a text file on the node. Every prompt gets a box of its own. If it isn't clear where one ends, the node asks
- **`references`** (wire): the same for all clips, see *Reference*. Type `@` in a prompt to choose one
- **`convert`** (*More settings*): see *Text Encode*

For one prompt with several seeds, use *Text Encode* and set `batch_size` in *Empty Latent*.
