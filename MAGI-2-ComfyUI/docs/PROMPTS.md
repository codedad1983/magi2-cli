# How to write prompts

[Back to the README](../README.md)

- **Official Prompt Guide:** **[sand.ai/resource/magi-2-prompt-guide](https://sand.ai/resource/magi-2-prompt-guide/)**
- **Official Enhancer Specs (structured JSON schema):** [`t2v.md`](https://github.com/SandAI-org/MAGI-2/blob/main/inference/prompt_enhancement/prompts/t2v.md) · [`i2v.md`](https://github.com/SandAI-org/MAGI-2/blob/main/inference/prompt_enhancement/prompts/i2v.md)

### What Format MAGI-2 Actually Reads
1. **Natural / 3-part prose (recommended for quick T2V, I2V & R2V):**
   - **Visual & Subject:** aesthetic/style, environment, lighting, lens/framing, and identity anchors.
   - **Chronological Action & Camera:** time-ordered beats that match your `seconds` value (avoid packing 15s of story into a 5s clip).
   - **Synchronized Audio:** spoken dialogue in quotes (`says "..."`), foley/SFX, ambience, or `"No music or speech."` for clean ambience.
2. **Official Enhancer JSON → Exact Markdown (auto-converted):** paste a JSON object matching the official T2V (`global_layer` + `dynamic_layer`) or I2V (`global_caption` + `shot_timeline`) schema directly into **`Text Encode`**, **`Prompt Batch`**, or **`Prompt Formatter`** — it is automatically rendered to MAGI-2's exact Markdown (`pe_markdown.py` parity).
3. **R2V Slot Labels (`@tags` auto-converted):** inside `Qwen3.5-27B`, MAGI-2 registers each reference as `ref_N / figure_N`, `ref_N / video_N`, or `ref_N / audio_N`. When `references` is connected to **`MAGI-2 · Text Encode`**, Prompt Guide tags are **automatically converted** (email-safe — e.g. `test@Image1.com` is untouched):

| Prompt Guide Tag | Converted Inside `Text Encode` (R2V) | Meaning |
| --- | --- | --- |
| `@Image1`, `@Image2`, ... *(or `@FigureN`)* | `figure_1`, `figure_2`, ... | N-th reference image |
| `@Video1`, `@Video2`, ... | `video_1`, `video_2`, ... | N-th reference video |
| `@Audio1`, `@Audio2`, ... | `audio_1`, `audio_2`, ... | N-th reference audio |
| `@Ref1`, `@Ref2`, ... | `ref_1`, `ref_2`, ... | Global reference slot across all modalities |

Want to preview or build the converted string before encoding? Drop in **`MAGI-2 · Prompt Formatter`** (zero VRAM, pure Python) and wire its `prompt` `STRING` output into `Text Encode` or `Prompt Batch`.

### Quick Examples

**T2V (3-part prose, 5s):**
```text
Handheld 35mm documentary shot at blue hour on a rain-soaked neon alley, shallow depth of field, warm tungsten reflections on wet asphalt. A courier pushes a bicycle past a steaming ramen stall, slows down, and glances toward the camera as the wind shakes the plastic curtain. Steady rain pattering on metal awnings, distant traffic hum, soft bicycle freewheel clicking, and the sizzling sound of the ramen grill. No music or speech.
```

**R2V (copy-pasteable with `@ImageN` tags — auto-converted to `figure_N`):**
```text
Cinematic live-action medium shot inside a glowing retro spaceship cockpit. @Image1 sits in the captain's chair beside @Image2 wearing a tiny headset. Over the first few seconds, @Image1 points cautiously at the flashing console while @Image2 calmly slams a big red button; colorful sparks and confetti burst from the control panel. Hum of ship engines, warning beeps, a crisp plastic click, and @Image1 laughs saying "Well, that wasn't the coffee button!"
```
