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
- **`keep_workflow`** (advanced, default on): puts prompt and workflow into the file. The file then also tells your card, RAM, SSD speed and the time of each step. Off: before you share private settings
- **`show_settings`** (default off): a line below the picture with size, seconds, steps, LoRA strength, attention, card and the time from *Run* to the finished clip. The picture stays as it is. Leave it off for a clip that you want to continue or improve: the line would go into the next one
- **`also`** (advanced, default nothing): a further file beside the clip. GIF: at most 640 pixels wide. WebP: in all colors, at the clip's size. single pictures: a folder of PNG files, without subtitles and settings. sound alone: WAV. None of them holds the workflow
- **`subtitles`** (wire): drawn into the picture. The text of an SRT file, with its times. Or one subtitle in each line: they then share the length of the clip
- **`while_decoding`** (advanced, default off): experimental. The pictures go from the decoder straight into the file, so both happen at once and a long clip needs much less RAM. The pictures are the same. Works if `images` comes straight from *Decode* and goes nowhere else; otherwise the clip is saved as usual
- **`encoder`** (advanced, default processor): *graphics card*, experimental, uses its own video encoder for H.264 and H.265, with another file size. If it can't, the processor does it. ProRes and `fits_discord` always use the processor

*Copy for Discord* copies the settings and times of the clip just saved, *Copy settings from a file…* those of an earlier one (MP4 or MOV).

Drop a clip onto ComfyUI's empty canvas to open its workflow. From Discord, take the clip with *Download*: a copy that was made smaller has lost it.
