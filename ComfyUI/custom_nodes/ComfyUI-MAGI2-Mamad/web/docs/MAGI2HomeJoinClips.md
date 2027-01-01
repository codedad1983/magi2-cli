Joins clips, from any program, into one film. Connect *Save Video*. Example: `magi2_home_join.json`.

The first clip decides size and frame rate. A clip without sound stays silent at its place.

- **`clip_1`, `clip_2` …** (wires): videos or pictures, in the film's order. Several clips from one *MAGI-2 Home Decode* need only one slot
- **`folder`**: all videos of a folder, in the order of their names, after the connected clips. A full path, or a folder in ComfyUI's output or input folder. Save the film into another one, or it is part of the next film
- **`transition`** (default cut)
  - cut
  - dissolve: the clips overlap, so the film gets shorter by each transition
  - through black: half of the time at the end of one clip, half at the start of the next
- **`seconds`** (default 0.5): how long a dissolve or *through black* takes, at most half of the shorter clip
- **`frame_fit`** (default pad): for clips of another shape. pad: black bars. crop: fills the picture
- **`same_loudness`** (default on): all clips as loud as the first one with sound, changed by at most 12 dB
- **`quality`** (default high)
  - high: MP4, plays everywhere
  - lossless: a large MOV for further editing
- **`cut_start`, `cut_end`** (advanced): seconds to cut off each clip, for example `0.5, 0, 1`. One number: for all clips
- **`sound_fade`** (advanced, default 0.02): for *cut*: seconds in which one sound passes into the next, against clicks
- **`width`, `height`** (advanced, default 0): 0: those of the first clip
- **`film_fps`** (advanced, default 0): 0: the frame rate of the first clip
- **`fps`** (advanced): only for clips that come as frames. Connect `fps` of *MAGI-2 Home Decode*
- **`audio`** (wire): the sound of clips that come as frames

**Every frame unchanged:** with *cut*, H.264 clips saved with the same settings are joined without coding their pictures again. With `cut_start` or `cut_end`, or with other settings of the same size, frame rate and colour format, choose *lossless*. For the sound too: *lossless*, `same_loudness` off, `sound_fade` 0, and one sample rate.
