# Improve a clip

A finished clip, also from another model, goes through MAGI-2's last steps once more: cleaner detail, at its own size or larger. Or paint an area, and only that is made again. The sound can stay. **Experimental.**

[![The face of a woman in a green wool hat, before and after: more freckles, clearer knit](../../samples/moose_improved.webp)](../../samples/moose_improved.mp4)

*From 640×368 to 896×512 with `strength` 0.35, enlarged. Click for the clip.* 5 seconds took 1 min 33 s on an RTX 5090.

**In *Templates*:** *MAGI-2 Improve a clip, or an area of it*, or the file `magi2_home_improve.json`. Or press *Improve it* under a finished clip in *Save Video*: the workflow opens with it.

## Steps

1. Choose the clip in *Your clip*.
2. In the prompt, describe the clip as it should be.
3. In *Improve Clip*, choose `strength` and `size`.
4. Press Run.

In your own workflow, *Improve Clip* takes the place of *Empty Latent*. Leave `denoise` in the sampler at 1. Or use the [block](text-to-video.md#as-one-block) *MAGI-2 Improve Clip*.

## Change only one area

1. Stop the clip in *Load Video* at a frame that shows the area well.
2. Click *Paint the area* in *Improve Clip*, paint it in the mask editor, and save.
3. Set `strength` to 0.8, and say in the prompt what should be there.

One mask counts for the whole clip. If the thing moves, connect one mask for each frame, from any node that follows objects.

## Settings that matter

| Setting | What to do |
|---|---|
| `strength` | Start with 0.35. Less stays closer to the clip. For something new in an area, 0.7 to 0.9. The sampler makes this share of its steps, at least 4 |
| `size` | *as it is*, or larger: more detail, more time |
| `sound` | *keep*, or *new*: made from the prompt, to fit the picture |
| `soft_edge`, advanced | 32 pixels in which old and new blend around the area |

[All settings](../reference/settings.md#magi-2-home-improve-clip)

To make a clip twice as large with twice the frames, use the [refiner](refiner.md).

## Problems

- **Faces change.** Lower `strength`.
- **A face no longer fits together.** Your area ends in the middle of it, and `strength` is near 1. Paint the whole face or nothing of it, or lower `strength`.
- **Tiny details disappear,** such as snow crystals on a hat. A lower `strength` keeps more: at 0.2 they stayed, at 0.35 they were gone.
- **Nothing changes.** Raise `strength`, and name the change in the prompt.
