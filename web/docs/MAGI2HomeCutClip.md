Keeps the good seconds of a clip, makes a loop of them, or changes their speed. Example: `magi2_home_cut.json`.

- **`video`** (wire): from *Load Video* or *Decode*
- **`from`**, **`to`** (default 0): the seconds to keep. `to` 0: the end of the clip
- **`loop`** (default off): for a clip that repeats
  - cut: start and end move to two moments that look alike, so the movement goes on
  - blend: the end also passes into the start. For clips without two such moments
- **`speed`** (default 1): 0.5 is slow motion, half as fast. 2 is twice as fast. All frames stay; the frame rate changes
- **`loop_search`** (advanced, default 1): how many seconds start and end may move for a loop
- **`blend_seconds`** (advanced, default 0.4): how long the end passes into the start. It uses the pictures before the start, so the clip may begin that much later
- **`keep_pitch`** (advanced, default on): voices and music keep their pitch at another speed. Off: like a tape, slower is lower
- **`audio`** (wire): the sound of a clip that comes as frames. Beside a video, it replaces the video's own
- **`fps`** (advanced): only for a clip that comes as frames. Connect `fps` of *Decode*

Outputs: `video` for *Save Video*, or `images`, `audio` and `fps` for *Save Clip*.
