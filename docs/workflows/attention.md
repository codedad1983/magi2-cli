# Cheaper attention

Full attention compares every token of the clip with every other. Mamad-Attn, Spark and Sol leave most of these pairs out. **Experimental, off by default:** they change the picture a little and can change what happens.

**File:** `magi2_home_attention.json`

## Which method?

- `spark` to be safe: we have judged it in more scenes.
- `mamad` to try our own.

For 5 seconds at 1280×720, both save about the same time.

## Does it help on my PC?

Only when the card, not the SSD, sets the pace. Look at the [report](../reference/report.md): if `card waited for the SSD` is near 0, it can help.

Calculated for an RTX 5090 with 24 GB in use, 32 GB of RAM and Spark at 30% from step 7, from Run to the finished MP4:

| Clip | SSD at 3.5 GB/s | SSD at 7 GB/s | SSD at 11.4 GB/s |
|---|---|---|---|
| 5 s at 896×512 | no gain | no gain | no gain |
| 10 s at 896×512 | no gain | 315 → 275 s | 313 → 274 s |
| 5 s at 1280×720 | no gain | 328 → 285 s | 326 → 284 s |
| four prompts, 5 s at 896×512 | 543 → 525 s | 532 → 499 s | 527 → 495 s |

[Time estimate](time-estimate.md) calculates it for your PC, but counts Mamad-Attn as full attention. A clip that is computed [in pieces](../your-pc.md#how-the-nodes-use-your-memory) always gets full attention.

## Steps

1. Open the workflow. To try Mamad-Attn, set the size in *Empty Latent* to 1280×720.
2. Press Run. `method` in *MAGI-2 Home Attention* is `full`, so this clip has full attention.
3. Set `method` to `mamad` or `spark`. Leave the rest as it is.
4. Press Run again and compare the two clips.

In a workflow of your own, the node goes between *Load Model*, or *Load LoRA*, and the sampler.

## Mamad-Attn

Our own method, `mamad`: tokens are grouped, and each group picks the single tokens that matter most to it and compares them exactly, about 1 in 5 pairs. The rest counts through averages; sound and text always see everything.

**Experimental.** Tuned on two scenes. Other scenes may come out worse.

We have judged two scenes, 5 seconds each. A knight at 1280×720, with Alissonerdx's LoRA, looked as good as with full attention, but it is one of the scenes we tuned on. A moose at 640×368, a new scene, passed too: with 16 steps without spots, with the LoRA in some clips with a faint pale spot in the first two frames.

- **Size:** on an RTX 5090 that does not wait for the SSD, it is faster than full attention from 1056×608 at 5 seconds, or 896×512 at 10 seconds. 5 seconds at 1280×720 in 8 steps took 146 instead of 165 s: 14.7 instead of 17.2 s per step.
- **For experts:** its time grows about as fast as the number of tokens, that of full attention much faster. On the same card, a layer takes 52 against 21 ms with full attention for 5 seconds at 640×368, and 163 against 244 ms at 1280×720. They are equal at about 35,000 tokens, with the kernels for RTX 30 at about 42,000.
- **RTX 30, 40 and 50:** with our own kernels. We tested all three sets on an RTX 5090. We have no times from cards such as an RTX 3090 or RTX 4090 yet: please send us yours.
- **Older cards:** in plain PyTorch, much slower than full attention.
- Clips with references, clips computed in pieces, several clips at once and `cfg` above 1 get full attention. The report says so.

[Send us your clips and times](https://github.com/mamad8c/ComfyUI-MAGI2-Mamad/issues), good or bad, above all if you see spots.

## Settings that matter

| Setting | What to do |
|---|---|
| `method` | `spark` keeps a fixed share of the pairs. `sol` and `spark adaptive` keep more or fewer, by `tau`. We have not judged a clip with `spark adaptive` |
| `keep` | For `spark`. Lower is faster and further from full attention. We judged 0.3, the default |
| `tau` | For `sol` and `spark adaptive`. Higher is faster and further from full attention. We judged `sol` at 0.9, the default |
| `first_step` | Keep 0, automatic: `mamad` starts at step 1, the others at step 7 of 16, 4 of 8 or 3 of 6. The first steps decide what happens in the clip: with `spark` and `sol` there, an action happened twice. We have judged these two only with 16 steps |
| `full_layers` | Keep `0, 1, 38, 39` |

[All settings](../reference/settings.md#magi-2-home-attention)

## What we saw

One seed per scene, 5 seconds, RTX 5090, 16 steps, cheaper attention from step 7.

| Scene | Attention | Time | Result |
|---|---|---|---|
| Moose, 896×512, in ComfyUI, SSD at 3.5 GB/s | full | 6 min 56 s | right |
| | Spark, 30% | 6 min 45 s | right, tiny differences |
| Dancer, 1280×720 ¹ | full | 4 min 51 s | her turn reverses once |
| | Spark, 30% | 4 min 4 s | the same fault, 2% less fine detail |
| Chess, 896×512 ¹ | full | 2 min 14 s | right |
| | Spark, 30% | 1 min 58 s | right, one pawn is missing |
| | Sol, 0.9 | 1 min 55 s | right, but no moustache, lighter glasses, other chess pieces |

¹ Only the steps, without loading and decoding, in a test program outside ComfyUI. For the dancer, 92 GB of experts or more were in RAM.

## What goes wrong most often

- **Specks or spots with `mamad`.** Set `method` to `full`.
- **No time is saved.** The SSD sets the pace, or the clip is computed in pieces.
- **The clip stops because the card is full.** With Spark or Sol, a clip that has begun cannot go on in pieces. Set `method` to `full`, or make the clip smaller or shorter.
- **Something small is missing or different.** Raise `keep`, or go back to `full`.
- **"This version of comfy_kitchen has no Sol-Attn and Spark-Attn for this card."** Update ComfyUI.
