# Keep the good seconds, make a loop, slow motion

*Cut Clip* takes the seconds you want from a clip. It can make a loop of them or change their speed. It needs no graphics card.

**In *Templates*:** *MAGI-2 Cut a clip, loop, slow motion*, or the file `magi2_home_cut.json`

## Steps

1. Choose your clip in *Load Video*.
2. In *Cut Clip*, set `from` and `to` in seconds.
3. Press Run.

## A loop

Set `loop` to *cut*. The node looks for two moments that look alike, near your start and your end, and cuts there: the clip repeats without a visible jump, and its sound goes on, too. It works best with movements that repeat, such as waves, fire or a walk.

If nothing looks alike, choose *blend*: the end passes into the start. The line below the node says when the start doesn't look like the end.

For new movement from the end back to the start, let MAGI-2 make it: [*Bridge*](bridge.md).

## Settings that matter

| Setting | What to do |
|---|---|
| `from`, `to` | The seconds to keep. `to` 0: the end |
| `loop` | *off*, *cut* or *blend* |
| `speed` | 0.5: half as fast. 2: twice as fast |
| `loop_search`, advanced | Seconds that start and end may move. Higher: a better match, perhaps a shorter clip |

## Good to know

- **All frames stay as they are;** only *blend* mixes the last ones.
- **Slow motion adds no frames:** 25 fps at `speed` 0.5 become 12.5. For smooth slow motion, make the clip with 25 fps, or put a node for frame interpolation behind it.
- **To add to a clip instead:** [*Continue Clip*](continue.md). **To put clips together:** [*Join Clips*](join.md).
