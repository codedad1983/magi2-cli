Several clips in one video, each with its name below it. Connect *Save Video*. Example: `magi2_home_compare.json`.

Sizes, lengths and frame rates may differ: a shorter clip holds its last picture.

- **`clip_1`, `clip_2` …** (wires): videos or pictures. Several clips from one *MAGI-2 Home Decode* need only one slot
- **`names`**: one line per clip, for example its settings
- **`layout`** (default auto)
  - auto: as large as possible on a PC and on a phone
  - side by side, one above the other, grid
  - moving line: the clips lie on each other, a line moves between them
  - difference: what each clip has other than the first. Black: the same
  - one after the other: each with its own sound
- **`sound_from`** (default 1): whose sound you hear. 0: silent. If that clip has none, the next one that has
- **`zoom`** (default 1): enlarges the same part of all clips
- **`zoom_x`, `zoom_y`** (advanced, default 0.5): the middle of that part, from 0 (left, top) to 1 (right, bottom)
- **`zoom_shows`** (advanced): only the part, or the whole picture and the part
- **`line_seconds`** (advanced, default 4): how long the moving line takes to both sides and back. 0: it stays in the middle
- **`difference_strength`** (advanced, default 4): how much brighter the difference is shown
- **`name_size`** (advanced, default 1): 0: no names
- **`width`** (advanced, default 0): of the whole video. 0: the clips keep their size, up to 3840 for all together
- **`fps`** (advanced): only for clips that come as pictures. Connect `fps` of *MAGI-2 Home Decode*
- **`audio`** (wire): the sound of clips that come as pictures. Beside videos only, it replaces the sound
- **`columns`** (advanced, default 0): how many clips beside each other, for the layouts auto and grid. 0: auto
