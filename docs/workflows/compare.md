# Compare clips

Several clips in one video, with their names: for a post, or to choose between settings.

**In *Templates*:** *MAGI-2 Compare clips side by side*, or the file `magi2_home_compare.json`: one prompt, one seed, with the LoRA in 8 steps and without it in 16.

## Steps

1. Write your prompt.
2. Change the settings of the two *Generation* nodes.
3. In *MAGI-2 Home Compare Clips*, write a name for each clip, one per line.
4. Press Run.

**One setting, several values:** [*Try Values*](try-values.md) makes the clips and writes the names.

**Finished clips:** connect one *Load Video* per clip to *MAGI-2 Home Compare Clips*. That takes seconds and needs no card.

## Layouts

| `layout` | For |
|---|---|
| auto | a post: as large as possible on a PC and on a phone |
| moving line | the same seed with two settings |
| difference | what a setting changes: black is the same |
| one after the other | hearing every sound |

**Faces, hands, texture:** set `zoom` to 3 and move the part with `zoom_x` and `zoom_y`. `zoom_shows` keeps the whole picture beside it.
