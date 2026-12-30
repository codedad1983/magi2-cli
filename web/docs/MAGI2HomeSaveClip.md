Saves a clip as H.264, H.265 or ProRes in ComfyUI's folder `output`, with a number behind its name. Takes the place of *Create Video* and *Save Video*. Needs FFmpeg.

- **`images`** (wire): from *Decode*
- **`audio`** (wire): from *Decode*. Empty: a silent clip
- **`fps`** (wire): from *Decode*, so that picture and sound stay together
- **`codec`** (default H.264): H.264 plays everywhere, H.265 makes smaller files, ProRes is for video editors
- **`quality`** (default high): higher keeps more detail and makes a larger file
- **`fits_discord`** (default off): the best H.264 quality under 10 MB. Replaces `codec`, `quality`, `ten_bit` and `sound`. Takes a little longer
- **`filename_prefix`** (advanced, default MAGI-2): the name before the number
- **`ten_bit`** (advanced, default off): finer gradients, if your player shows them. ProRes always has them
- **`sound`** (advanced, default AAC): AAC for sharing, lossless for editing
- **`keep_workflow`** (advanced, default on): puts prompt and workflow into the file. Off: before you share private settings
