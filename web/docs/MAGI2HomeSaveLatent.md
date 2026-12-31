Saves video and sound as they come from the sampler. *Load Latent* opens them again: to decode them later or in another way, or to go on from them.

- **`samples`** (wire): either output of the sampler. All clips of a batch go into one file, clips of different sizes into one each
- **`filename_prefix`** (default MAGI-2): the file's name in `output/latents`. A number is added. `fox/take` goes into the folder `fox`
- **`keep_workflow`** (advanced, default on): the file holds the workflow with your prompt: drop it on the page to open it. Turn off before sharing private settings
- **`format`** (advanced, default *our nodes*): *MAGI-2-ComfyUI* writes a file that *Load Saved Clip* of Alissonerdx's nodes opens, in `output/magi2_saved`

The numbers stay exactly as they are, so the decoded clip is the same. 5 seconds at 1280×720 take about 12 MB. ComfyUI's own *Save Latent* works with these clips too.
