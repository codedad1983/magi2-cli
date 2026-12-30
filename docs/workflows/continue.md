# Continue a clip

Your clip goes on: same people, light and voice, and movements don't stop where the new part begins. You get the old and the new part as one clip. The old part is not computed again.

Experimental: fine textures come out a little sharper after the join.

**In *Templates*:** *MAGI-2 Continue a clip*, or the file `magi2_home_continue_lora_8_steps.json`

Also as [one block](text-to-video.md#as-one-block) for your own workflows: *MAGI-2 Continue Clip*.

## Steps

1. Choose the clip in *Your clip*. It can come from any program, with or without sound.
2. In the prompt, say what happens next. Name the people as they look in the clip.
3. In *Continue Clip*, set `seconds`: how much to add.
4. Press Run.

To go on again, load the finished clip. To change a part in the middle, use [*Change Seconds*](change-seconds.md); to lead into another clip, [*Bridge*](bridge.md).

## Settings that matter

| Setting | Node | What to do |
|---|---|---|
| `seconds` | *Continue Clip* | How much to add |
| `strength_model` | *Load LoRA* | 0.4, not 0.8 as elsewhere: with more, textures get sharper after the join |
| `steps` | *Sampler* | 8 with the LoRA, 16 without |
| `width`, `height` | *Continue Clip*, advanced | Leave both at 0: the clip keeps its size, up to 1280×720 in area. At a smaller size, the old part looks sharper than the new one |
| `memory_seconds` | *Continue Clip*, advanced | 5: the model sees the last 5 seconds at half size, picture and sound. With 0, movements start anew |
| `match_colors` | *Continue Clip*, advanced | On: the new part gets the brightness, contrast and colours of the old one |

[All settings](../reference/settings.md#magi-2-home-continue-clip)

References, several prompts, LoRAs, *Small Steps* and *Attention* work as in other workflows: *Continue Clip* only takes the place of *Empty Latent*.

## Time

3 min 35 s on an RTX 5090, from Run to the finished MP4: 5 new seconds at 1280×720.

## Problems

- **Most of the old clip is missing.** Use *MAGI-2 Home Decode*: other decoders give only the second that the model saw and the new part.
- **The person does the same thing again.** Write only what comes next, not what the clip already shows.
