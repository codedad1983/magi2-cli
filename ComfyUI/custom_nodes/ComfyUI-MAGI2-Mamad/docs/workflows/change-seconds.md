# Change some seconds

Make a part of a finished clip again, with other words: picture, sound or both. Everything before and after it stays as it is. **Experimental.**

**In *Templates*:** *MAGI-2 Change some seconds of a clip*, or the file `magi2_home_change_seconds.json`. Or press *Change some seconds* under a finished clip in *Save Video*: the workflow opens with it.

## Steps

1. Choose the clip in *Your clip*. It can come from any program, with or without sound.
2. In *Change Seconds*, set `from` and `to (0: end)`, in seconds.
3. In the prompt, describe the whole clip as it should be: people and place as they look, and what happens in the new part.
4. Press Run. You get the whole clip.

In your own workflow, *Change Seconds* takes the place of *Empty Latent*.

## Settings that matter

| Setting | What to do |
|---|---|
| `from`, `to (0: end)` | Begin and end where little moves |
| `change` | *picture*: the sound stays, for example music. *sound*: only another sentence or noise |
| `seen_seconds`, advanced | 3: how much the model sees before and after the new part. More takes longer |
| `batch_size`, advanced | Several versions to choose from |

[All settings](../reference/settings.md#magi-2-home-change-seconds)

## Problems

- **The new part does the same again.** Say in the prompt what is different, and use another `seed`.
- **A sentence is cut off.** Begin just before the old sentence and end just after it. About 12 words fit into 5 seconds.
- **The new part ends a little later than you set.** The model makes four frames at a time. The report shows the exact second.
