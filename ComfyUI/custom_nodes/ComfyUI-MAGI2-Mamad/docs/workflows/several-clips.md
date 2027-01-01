# Several clips in one run

Clips from several prompts or seeds, computed together. They share the reading from the SSD: the slower it is, the more time you save.

**In *Templates*:** *MAGI-2 Several prompts in one run*, or the file `magi2_home_several_prompts.json`

## Steps

1. In *MAGI-2 Home Text Encode (Several Prompts)*, write one prompt per box. *Add prompt* makes another box, the × removes one.
2. Press Run. Every prompt becomes its own video.

**You have a list already?** Paste it into a box, for example an assistant's answer, or drop a text file on the node. Every prompt gets a box of its own. If it isn't clear where one ends, the node asks.

To stop a clip that you don't like, press its button in the node, such as *Stop clip 2 ×*. The others go on. *Take it now* ends all of them after the current step and keeps them as they are.

**Prompts from other nodes:** connect one *Text Encode* per prompt to *MAGI-2 Home Join Texts*.

All clips have the same size, length, steps, first picture, sound and references. If these must differ, use [Clips with different settings](different-clips.md).

## One prompt, several seeds

Four clips to choose from, in 8 steps with [Alissonerdx's LoRA](lora-8-steps.md).

**In *Templates*:** *MAGI-2 Four clips to choose from*, or the file `magi2_home_several_seeds.json`

Set their number as `batch_size` in *Empty Latent*. They get `seed`, `seed` + 1 and so on. For a larger version of the best one, write its seed into *Sampler*, set `batch_size` to 1 and choose the size: it becomes a similar clip, not the same.

To stay close to the best one, make [variations](variations.md) of it.

## Time

5 seconds, at 896×512 unless noted:

| PC | Clips | One alone | In one run, per clip |
|---|---|---|---|
| RTX 5090, 24 GB used, 32 GB of RAM, SSD 3.5 GB/s | 4 | 6 min 56 s | 2 min 11 s |
| RTX PRO 4000, 24 GB of RAM, SSD 7.4 GB/s, 640×368 | 4 | — | 2 min 42 s |
| A40, 50 GB of RAM, SSD 13 GB/s | 2 | 8 min 11 s | 7 min 8 s |

[Time estimate](time-estimate.md) shows the best number of clips for your PC.

## The same clip as alone?

As good, but not the same: details and movements can differ, because the clips share the choice of the experts that get more bits. For the same clip as alone, use [*Run Together*](different-clips.md).

## Problems

- **The clips are computed one after the other.** This happens with other samplers than *euler*, *uni_pc*, *res_multistep* and *dpmpp_2m*, with `cfg` above 1, with only some of the steps, or if the card has no room: each further clip at 896×512 needs 2.84 GB. [*Run Together*](different-clips.md) shares the reading with any settings.
