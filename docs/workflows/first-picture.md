# Start with your picture

The first frame of the clip is your picture; the model makes the rest.

**File:** `magi2_home_first_frame.json`

## Steps

1. Choose the picture in *Load Image*.
2. In the prompt, say what happens next: who moves, how, and what one hears.
3. Press Run.

## Settings that matter

| Setting | Node | What to do |
|---|---|---|
| `width`, `height` | *Empty Latent* | Take the shape of your picture, in steps of 16. Upright picture: 512 and 896 |
| `frame_fit` | *Empty Latent* | For a picture of another shape. `crop` cuts the edges, `pad` adds black, `stretch` distorts |
| `seed` | *Sampler* | Another number gives another continuation |

## Time

About the same as [text to video](text-to-video.md#time).

## What goes wrong most often

- **The contrast is harder than in a clip from text alone.** We saw it most in a hazy scene. More bits do not change it.
- **A similar person appears twice.** This happened in a crowd. Choose a picture with few people.
- **A movement breaks.** Try another seed.
- **Your picture is cut.** Set the clip to the picture's shape, or `frame_fit` to `pad`.

Ending with a given picture is on the [roadmap](../roadmap.md). To show a person without starting from the picture, use [references](references.md).
