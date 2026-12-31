Saves the scene in `output/magi2_scenes` and shows the film so far. After a Run with stills, it shows them side by side with their numbers.

- **`scene`** (wire): from *Scenes*
- **`images`, `audio`** (wires): from *MAGI-2 Home Decode*
- **`samples`** (wire): from the sampler. Also saves the scene undecoded, as a `.latent` file. Copied to `output/latents`, *Load Latent* reads it

`video` is the film so far, for example for an upscaler.
