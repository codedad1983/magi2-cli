Joins the prompts of several *Text Encode* nodes, so that one sampler computes their clips together.

Connect `batch_size` to *Empty Latent*, so that every prompt gets its clip.

- **`text_1`, `text_2` …** (wires): one encoded prompt each. A new slot appears when the last one is connected, up to 100
