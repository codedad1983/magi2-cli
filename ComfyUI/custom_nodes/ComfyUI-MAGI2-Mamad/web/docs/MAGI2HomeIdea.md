Experimental. Writes a long, exact prompt from one sentence, on your PC. On a card with 24 GB or more, nothing has to be downloaded: Qwen3.5-27B, which reads the prompts of MAGI-2, writes it too.

**Time:** about 20 seconds on an RTX 5090 with Qwen3.5-27B. The next Run with the same idea takes none.

Connect the output to `prompt` of *Text Encode*. Press *Write the prompt*, or Run for prompt and clip together.

The prompt appears in the node, and you can change it. Your text stays when you change a setting. A new idea or the button writes a new one. Empty the box and run it to get the written one back.

- **`idea`**: one sentence, in any language. What you name is kept: people, words they say, camera, music, several scenes
- **`seconds`** (default 5): the length of the clip, as in *Empty Latent*. In a film, the length of each scene
- **`scenes`** (default 1): more than 1 writes a film of so many scenes, for `scenes` of *Scenes*. Each one gets its own box. A scene goes on where the last one ends, or begins a new shot with `cut: yes`
- **`seed`** (default 0): another number gives another prompt. The same idea, seed and settings give the same one, and the clip isn't made again
- **`picture`** (wire): the writer looks at it
- **`picture_is`** (default first picture): `first picture`: the clip begins with it. `ref_1`: a reference. `only for the idea`: MAGI-2 doesn't get it, so the prompt describes it. Connect the picture to MAGI-2 too, except for the last
- **`writer`** (default auto): auto takes Qwen3.5-27B on a card with 24 GB or more. On a smaller card, it takes the largest Qwen3.5 or Gemma 4 in `models/text_encoders` that fits. If there is none, press *Download* in the node: Qwen3.5-9B, 7.3 GB
- **`temperature`** (default 0.7): lower stays closer to your sentence, higher adds more of its own
- **`max_tokens`** (default 2048): the longest prompt that it may write. A film gets at least 512 for each scene

**Ollama or LM Studio:** choose it as `writer`. `address` is empty for this PC, or another PC in your network: its address, a colon and the port (11434 for Ollama, 1234 for LM Studio). `model_name` is empty for the model listed at the top there.

The writer leaves the card before the clip starts.
