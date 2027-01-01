# Start or end with your picture

Your picture is the first frame of the clip, and MAGI-2 makes the rest. A last picture is possible too.

**In *Templates*:** *MAGI-2 Image to video, from your photo*, or the file `magi2_home_first_frame.json`

## Steps

1. Choose the picture in *Load Image*.
2. In the prompt, say what happens next: who moves, how, and what one hears.
3. Press Run.

To show a person without starting from the picture, use [references](references.md).

## Settings that matter

| Setting | Node | What to do |
|---|---|---|
| `shape` | *Empty Latent* | *as first_frame*: the clip takes the shape of your picture. Choose another one, and `frame_fit` says what happens to the picture |
| `size` | *Empty Latent* | Larger shows more detail and takes longer |
| `frame_fit` | *Empty Latent* | For a picture of another shape. `crop` cuts the edges, `pad` adds black, `stretch` distorts |
| `seed` | *Sampler* | Another number gives another continuation |

## Time

As for [text to video](text-to-video.md#time).

## Faster, at 1280×720

**In *Templates*:** *MAGI-2 1280x720, image to video from your photo*, or the file `magi2_home_first_frame_small_steps.json`

8 steps with [Alissonerdx's LoRA](lora-8-steps.md), the first six [at a smaller size](small-steps.md).

## The last picture

**Experimental:** the model was not made for it. 2 of our 5 test clips came out right, so make several seeds, for example with `batch_size`, and keep the best.

**In *Templates*:** *MAGI-2 Start and end with your pictures*, or the file `magi2_home_first_last_frame_lora_8_steps.json`

1. Choose your pictures in *First picture* and *Last picture*. Without a first picture, the model often shows the last one at the beginning too.
2. In the prompt, say how the scene gets from the first picture to the last.
3. If the [LoRA for 8 steps](lora-8-steps.md) is missing, press *Download* in *Load Model*.
4. Press Run.

For 16 steps, bypass *Load LoRA* (Ctrl+B) and set `steps` to 16. In your own workflow, connect the picture to `last_frame` of *Empty Latent*, and the Wan 2.2 VAE to its `vae`.

The clip ends one frame before your picture. With a first and a last picture, it can be up to 2 frames longer or shorter than you asked for.

## Problems

- **The contrast is harder than in a clip from text alone,** above all in haze. More bits do not change it.
- **A similar person appears twice.** Choose a picture with few people.
- **A movement breaks.** Try another seed.
- **Your picture is cut.** Give the clip the shape of the picture, or set `frame_fit` to `pad`.
