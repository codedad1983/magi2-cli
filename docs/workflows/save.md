# Save a clip for Discord or for editing

*MAGI-2 Home Save Clip* writes the clip as H.264, H.265 or ProRes, in a quality you choose, or as large as Discord allows.

## Steps

1. Connect `images`, `audio` and `fps` from *Decode* to *Save Clip*. It takes the place of *Create Video* and *Save Video*.
2. Press Run. The clip appears in the node and as `MAGI-2_00001.mp4` in ComfyUI's folder `output`.

It needs FFmpeg. If it is missing, install `imageio-ffmpeg` with ComfyUI's Python and restart ComfyUI.

**For Discord:** switch on `fits_discord`. The node takes the best quality under 10 MB, for an account without Nitro.

**Your prompt is in the file,** with the whole workflow. The file also tells your card, RAM, SSD speed and the time of each step. Before you share a clip, you can switch off `keep_workflow` under *More settings*.

**"Which settings, and how long did it take?"** Set `show_settings` to *on*: a line below the picture says it.

> 896×512 · 5 s · 8 steps · LoRA v3 at 0.4 · Mamad-Attn · RTX 5090 · made in 3 min 37 s

For the text of a message, press *Copy for Discord* below the node. *Copy settings from a file…* does the same for a clip you made earlier. Clips from before 2.8.4 and from *Save Video* give size and settings, but no card and no time.

## Open the workflow of a clip

Drop the clip onto ComfyUI's empty canvas. It works with every `codec`, and with clips from *Save Video*.

**From Discord:** take the clip with *Download*. A copy that was made smaller has lost its workflow.

## Settings that matter

| Setting | What to do |
|---|---|
| `codec` | *H.264* plays everywhere. *H.265* makes smaller files. *ProRes* is for video editors |
| `quality` | Higher keeps more detail and makes a larger file |
| `show_settings` | *on* adds the line, *on, with the seed* also the seed |
| `ten_bit`, advanced | Finer gradients in H.264 and H.265, if your player shows them. ProRes always has them |
| `sound`, advanced | *AAC* for sharing, *lossless* for editing |

[All settings](../reference/settings.md#magi-2-home-save-clip)

## Problems

- **The browser shows no picture.** Use H.264 without `ten_bit`, or open the file in a video player.
- **"too long or too large for Discord's 10 MB"** under the node: the clip was saved in the `quality` you chose. Make it shorter or smaller.
