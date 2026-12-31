Loads clips from *Save Latent*, and those that *Decode* saved because it failed.

- **`file`**: from `output/latents`, the newest first. Clips whose decoding failed come last, also those that Alissonerdx's nodes saved in `output/magi2_saved`. A new file appears after pressing *R*

`samples` goes to *Decode* or *Refiner*. `latent` goes to a sampler: to change the clip with `denoise` below 1, or to do the steps that are missing.

ComfyUI's own *Load Latent* reads the same files from the folder `input`.
