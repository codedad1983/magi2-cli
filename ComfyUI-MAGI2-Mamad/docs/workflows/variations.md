# Variations of a clip you like

The same scene once more with other details, in picture and sound.

**In *Templates*:** *MAGI-2 More clips like the one you like*, or the file `magi2_home_variations.json`

## Steps

1. Take over the prompt, the size, the length, the steps and the LoRA of your clip.
2. Write its seed into `clip_seed` of *Variation*.
3. Press Run. You get four variations.

In your own workflow, connect *Variation* to `noise` of *Sampler (Advanced)*.

**One of the four again:** its `variation_seed` stands in the [report](../reference/report.md). Write it into *Variation* and set `batch_size` to 1.

## Settings that matter

| Setting | What to do |
|---|---|
| `variation` | 0.2. Lower stays closer to your clip, higher goes further away. 0 is your clip, 1 another one |
| `variation_seed` | Each number gives another variation |
| `batch_size`, in *Empty Latent* | How many variations one run makes. They take `variation_seed`, `variation_seed` + 1 and so on |
| `sound_variation`, advanced | Its own value for the sound. -1: as `variation` |

**The seed of your clip** stands in the sampler. If the clip came from a batch, its seed is in the report: the second clip has `seed` + 1.
