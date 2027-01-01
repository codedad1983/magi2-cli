# New seconds between two clips, or a loop

MAGI-2 makes the seconds between two clips, with the movement, light and sound of both. With one clip, the new part leads from its end back to its start: a loop. **Experimental.**

**In *Templates*:** *MAGI-2 New seconds between two clips, or a loop*, or the file `magi2_home_bridge.json`

To put clips one after the other, with a cut or a dissolve, use [*Join Clips*](join.md).

## Steps

1. Choose the first clip in *Your clip* and the second in *Next clip*. For a loop, select *Next clip* and press Ctrl+B.
2. In the prompt, say what happens between the two.
3. In *Bridge*, set `seconds`: how long the new part is.
4. Press Run. You get both clips and the new part as one.

In your own workflow, *Bridge* takes the place of *Empty Latent*.

## Settings that matter

| Setting | What to do |
|---|---|
| `seconds` | 3 for two clips at the same place, 5 or more for a way from one place to another |
| `result` | *only the new part*: for your video editor |
| `next_seconds`, advanced | 1: how much of the next clip's start the model sees, so that the new part ends in its movement |
| `match_colors`, advanced | On: the colors change from those of the first clip to those of the next |

Both clips get the size of the first one, at most 1280×720 in area. [All settings](../reference/settings.md#magi-2-home-bridge)

## Time

3 new seconds at 896×512 took 1 min 56 s in 8 steps on an RTX 5090, with the QTIP Mix.

## Problems

- **It cuts instead of moving on.** Add "One continuous shot without a cut", say how the camera gets from one place to the other, and raise `seconds`.
- **You see where the new part begins and ends.** Between two very different places, the picture can cut at the beginning, and people in a crowd can change at the end.
