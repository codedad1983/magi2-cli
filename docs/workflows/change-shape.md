# From 16:9 to 9:16, square or wider

Gives a finished clip, also from another model, another shape. MAGI-2 paints what is missing around it. What happens in the clip stays, and so does its sound. **Experimental.**

[![A railway hall in 16:9. Beside it the same clip in 9:16, now with a glass roof, a tiled floor and the people's legs](../../samples/station_tall.webp)](../../samples/station_tall.mp4)

*From 896×512 to 512×896. The roof, the floor and the legs are new. Click for the clip.* 5 seconds took 2 min 12 s on an RTX 5090 with 75% of the [experts](fewer-experts.md).

**In *Templates*:** *MAGI-2 Make a clip tall, square or wide*, or the file `magi2_home_change_shape.json`

## Steps

1. Choose the clip in *Your clip*.
2. In the prompt, describe the whole picture, also what is above, below or beside the clip: "Above them the high glass roof of the hall, below them the shiny stone floor."
3. In *Change Shape*, choose `shape`.
4. Press Run.

In your own workflow, *Change Shape* takes the place of *Empty Latent*. Leave `denoise` in the sampler at 1.

## Settings that matter

| Setting | What to do |
|---|---|
| `shape` | 9:16 for phones, 1:1 square, 21:9 as in the cinema |
| `size` | *as the clip*: as many pixels as now. A clip of 1280×720 becomes 720×1280, and lies in it at 720×405. *the clip keeps its size*: here 1280×2272, which takes longer |
| `zoom` | 1 shows the whole clip. Higher: the clip is larger, its sides are cut off, and less is painted. From 16:9 to 9:16, `zoom` 1.6 paints half of the picture instead of two thirds |
| `place` | Where the clip lies: middle, left, right, top or bottom |
| `follow` | With a `zoom` above 1: a mask of what has to stay in the picture. One for the whole clip, or one for each frame from any node that follows objects |
| `strength`, advanced | 1: the new part is painted from the prompt and the clip alone. Lower: the clip's blurred edges show through in it |
| `soft_edge`, advanced | 32 pixels inside the clip's edge in which old and new blend |

[All settings](../reference/settings.md#magi-2-home-change-shape)

## Problems

- **Above and below the clip is only a blur.** Your workflow is from before 2.9.5: set `strength` in *Change Shape* to 1.
- **One can see where the clip ends.** Raise `soft_edge`, and name the light and the place in the prompt.
- **Something else is painted than you want.** Describe the outside in more detail, or use another `seed`. `batch_size` makes several versions.
- **"Nothing is missing".** The clip has that shape already, or `zoom` cuts so much off that it fills the picture.
