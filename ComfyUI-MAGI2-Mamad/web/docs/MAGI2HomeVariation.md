Makes variations of a clip you like. Connect it to `noise` of *Sampler (Advanced)* and leave prompt, size, length and steps as they were. Example: `magi2_home_variations.json`.

- **`clip_seed`** (default 42): the seed of the clip you like. The sampler's own seed is then not used
- **`variation`** (default 0.2): how different the new clip is. 0: the same clip. 1: another clip
- **`variation_seed`** (default 1): each number gives another variation. With `batch_size` 4 in *Empty Latent*, one run makes four
- **`sound_variation`** (advanced, default -1): the same for the sound. -1: as `variation`. Picture and sound are made together, so each still follows the other
