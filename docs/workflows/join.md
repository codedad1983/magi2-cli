# Join clips into a film

Two or many clips, from any program, become one film. It needs no card.

**In *Templates*:** *MAGI-2 Join clips into a film*, or the file `magi2_home_join.json`

## Steps

1. Choose your clips. For more, copy a *Load Video* and connect it to the next free slot of *Join Clips*.
2. Choose the `transition` and its `seconds`.
3. Press Run.

**Clips that don't look alike:** give one the colors and the grain of the other with [*Match Look*](match-look.md).

**Many clips:** write their folder into `folder` and bypass the *Load Video* nodes (Ctrl+B). They come in the order of their names. Save the film into another folder, or it is part of the next one.

## Settings that matter

| Setting | What to do |
|---|---|
| `transition` | *cut*, *dissolve* or *through black* |
| `frame_fit` | For clips of another shape: *pad* adds black bars, *crop* fills the picture |
| `same_loudness` | On: all clips get as loud as the first one with sound, changed by at most 12 dB |
| `quality` | *high* plays everywhere, *lossless* is a large file for further editing |
| `cut_start`, `cut_end`, advanced | Seconds to cut off each clip: `0.5, 0, 1`. One number is for all clips |

The first clip decides size and frame rate. [All settings](../reference/settings.md#magi-2-home-join-clips)

## What stays unchanged

| | Pictures | Sound |
|---|---|---|
| *cut*, *high*, H.264 clips saved with the same settings and not shortened | copied, bit for bit | coded again |
| *cut*, *high*, other clips | coded again, in high quality | coded again |
| *cut*, *lossless* | bit for bit, if size, frame rate and color format are those of the first clip | bit for bit with `same_loudness` off, `sound_fade` 0 and one sample rate |

*dissolve* and *through black* change only the pictures of the transition; the rest is as above, but always coded again with *high*.

## Problems

- **The film is shorter than its clips.** With *dissolve*, neighbors overlap. *cut* and *through black* keep every second.
- **You want new seconds between two clips,** with movement from one to the other: [*Bridge*](bridge.md).
