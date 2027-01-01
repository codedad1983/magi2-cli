# Continue a clip

Your clip goes on: same people, light and voice, and movements don't stop where the new part begins. You get the old and the new part as one clip. **Experimental:** fine textures come out a little sharper in the new part.

**In *Templates*:** *MAGI-2 Continue a clip*, or the file `magi2_home_continue_lora_8_steps.json`. Or press *Continue it* under a finished clip in *Save Video*: the workflow opens with it.

## Steps

1. Choose the clip in *Your clip*. It can come from any program, with or without sound.
2. In the prompt, say what happens next. Name the people as they look in the clip.
3. In *Continue Clip*, set `seconds`: how much to add.
4. Press Run. To go on again, choose the finished clip in *Your clip*.

In your own workflow, *Continue Clip* takes the place of *Empty Latent*. References, several prompts, LoRAs, *Small Steps* and *Attention* work as before. With *Small Steps*, set `scale` to 0.75: at 0.5 the place can change where the new seconds begin. Or use the [block](text-to-video.md#as-one-block) *MAGI-2 Continue Clip*.

To change a part in the middle, use [*Change Seconds*](change-seconds.md). To lead into another clip, use [*Bridge*](bridge.md).

## What happened before

Experimental. Set `where` in *Continue Clip* to *before*: the new seconds come in front of your clip and end in its first picture. In the prompt, say what happens until then, and end with what the clip's first picture shows. Your clip and its sound stay as they are.

The model sees the clip's first second, and the 5 seconds after it at half size.

## Settings that matter

| Setting | Node | What to do |
|---|---|---|
| `where` | *Continue Clip* | *after*: what happens next. *before*: what happened until then |
| `strength_model` | *Load LoRA* | 0.4, not 0.8 as elsewhere: with more, textures get sharper in the new part |
| `steps` | *Sampler* | 8 with the LoRA, 16 without |
| `width`, `height` | *Continue Clip*, advanced | Leave both at 0: the clip keeps its size, up to 1280×720 in area. At a smaller size, the old part looks sharper than the new one |
| `seen_seconds` | *Continue Clip*, advanced | 1: the model sees the last second at full size, so that movements go on. With 0, it sees only the last picture |
| `memory_scale` | *Continue Clip*, advanced | 0.5: the model sees the 5 seconds before that at half size, so that people keep their look when they come back. 0.05: it only hears them |
| `match_colors` | *Continue Clip*, advanced | On: the new part gets the brightness, contrast and colors of the old one |

[All settings](../reference/settings.md#magi-2-home-continue-clip)

## Time

3 min 35 s on an RTX 5090, from Run to the finished MP4: 5 new seconds at 1280×720.

## Problems

- **Most of the old clip is missing.** Use *MAGI-2 Home Decode*: other decoders give little more than the new part.
- **The person does the same thing again.** Write only what comes next, not what the clip already shows.
