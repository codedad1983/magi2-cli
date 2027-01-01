# Compare clips

*Compare Clips* puts several clips into one video, with their names: for a post, or to choose between settings.

**In *Templates*:** *MAGI-2 Compare clips side by side*, or the file `magi2_home_compare.json`: one prompt, one seed, with the LoRA in 8 steps and without it in 16.

## Steps

1. Write your prompt.
2. Change the settings of the two *Generation* nodes. For more clips, copy a *Generation* and connect it to the next free slot of *Run Together*.
3. In *Compare Clips*, write a name for each clip, one per line.
4. Press Run.

**Finished clips:** connect one *Load Video* per clip to *Compare Clips*. That needs no card.

**One setting, several values:** [*Try Values*](try-values.md) makes the clips and writes the names.

## Settings that matter

| Setting | What to do |
|---|---|
| `layout` | How the clips are shown, see below |
| `zoom` | 3 shows faces, hands and texture. Move the part with `zoom_x` and `zoom_y`, advanced |
| `zoom_shows`, advanced | *whole picture and part* keeps the whole picture beside it |
| `sound_from` | The clip whose sound you hear. 0: silent |

| `layout` | For |
|---|---|
| *auto* | a post: as large as possible on a PC and on a phone |
| *moving line* | the same seed with two settings |
| *difference* | what a setting changes: black is the same |
| *one after the other* | hearing every sound |

[All settings](../reference/settings.md#magi-2-home-compare-clips)
