A person, an object, a place, a style, a movement or a voice for the clip to follow. Experimental.

- Picture: the clip takes over face, hair and clothes. Hard cuts happen, and a clip can begin with the picture itself: try several seeds and keep the best clip.
- Video: the clip can follow the movements, but can lose them after a sudden change of direction.

One node behind the other gives `ref_1`, `ref_2` and so on. Connect the last one to *Text Encode* and to *Encode References*, use the names in the prompt, and say what to keep of each. *MAGI-2 Home References* takes all of them in one node.

- **`references`** (wire): the references before this one
- **`image`** (wire): a picture; each one of a batch is its own reference. At full size it adds about a seventh of a 5 s clip at 896×512
- **`video`** (wire): a video, best from 2 to 30 s long. At full size, 5 s count as much as the clip itself: `video_scale` in *Encode References* makes it less
- **`audio`** (wire): a sound, best from 2 to 30 s long. Beside a video, it replaces the video's own
- **`fps`** (advanced, default 12.5): frames per second of a video that comes as single frames
- **`video_sound`** (advanced, default on): also uses the sound inside the video
- **`too_long`** (advanced, default stop): for a video or sound of more than 30 s. stop: it is used whole, and a notice says so. cut: only its first 30 s are used

The reference nodes of MAGI-2-ComfyUI and ComfyUI-MAGI2Wrapper fit our nodes too.
