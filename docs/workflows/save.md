# Save a clip for Discord or for editing

*MAGI-2 Home Save Clip* writes the clip as H.264, H.265 or ProRes, in a quality you choose, or as large as Discord allows.

## Steps

1. Connect `images`, `audio` and `fps` from *Decode* to *Save Clip*. It takes the place of *Create Video* and *Save Video*.
2. Press Run. The clip appears in the node and as `MAGI-2_00001.mp4` in ComfyUI's folder `output`.

It needs FFmpeg. If it is missing, install `imageio-ffmpeg` with ComfyUI's Python and restart ComfyUI.

**For Discord:** switch on `fits_discord`. The node takes the best quality under 10 MB, for an account without Nitro.

**Your prompt is in the file,** with the whole workflow. Before you share a clip, you can switch off `keep_workflow` under *More settings*.

## Settings that matter

| Setting | What to do |
|---|---|
| `codec` | *H.264* plays everywhere. *H.265* makes smaller files. *ProRes* is for video editors |
| `quality` | Higher keeps more detail and makes a larger file |
| `ten_bit`, advanced | Finer gradients in H.264 and H.265, if your player shows them. ProRes always has them |
| `sound`, advanced | *AAC* for sharing, *lossless* for editing |

[All settings](../reference/settings.md#magi-2-home-save-clip)

## Problems

- **The browser shows no picture.** Use H.264 without `ten_bit`, or open the file in a video player.
- **Too large for Discord even so.** Make the clip shorter or smaller.
