# Improve a clip

A finished clip, also from another model, goes through MAGI-2's last steps once more: cleaner detail, at its own size or larger. Or paint an area, and only that is made again. Its sound can stay.

**File:** `magi2_home_improve.json`

## Steps

1. Choose the clip in *Your clip*.
2. In the prompt, describe the clip as it should be.
3. In *Improve Clip*, choose `strength` and `size`.
4. Press Run.

In your own workflow, *Improve Clip* takes the place of *Empty Latent*. Leave `denoise` in the sampler at 1.

## Change only one area

1. Put a picture of the clip into *Load Image*, right-click it, choose *Open in Mask Editor* and paint the area.
2. Connect its `MASK` to `area` of *Improve Clip*.
3. Set `strength` to 0.7 or more, and say in the prompt what should be there.

One mask counts for the whole clip. If the thing moves, connect one mask for each frame, from any node that follows objects.

## Settings that matter

| Setting | What to do |
|---|---|
| `strength` | Start with 0.35. Less stays closer to the clip. For something new, 0.7 to 1. The sampler makes this share of its steps, at least 4 |
| `size` | *as it is*, or larger: more detail, more time |
| `sound` | *keep*, or *new*: made from the prompt, to fit the picture |
| `soft_edge`, advanced | 32 pixels in which old and new blend around the area |

[All settings](../reference/settings.md#magi-2-home-improve-clip)

To make a clip twice as large with twice the frames, use the [refiner](refiner.md).

## Problems

- **Faces change.** Lower `strength`.
- **Nothing changes.** Raise `strength`, and name the change in the prompt.
