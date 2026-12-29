# Cheaper attention

Full attention compares every token of the clip with every other. Spark and Sol leave most of these pairs out. **Experimental, off by default:** they change the picture a little and can change what happens.

**File:** `magi2_home_attention.json`

## Does it help on my PC?

Only when the card, not the SSD, sets the pace. Look at the [report](../reference/report.md): if `card waited for the SSD` is near 0, it can help.

Calculated for an RTX 5090 with 24 GB in use, 32 GB of RAM and Spark at 30% from step 7, from Run to the finished MP4:

| Clip | SSD at 3.5 GB/s | SSD at 7 GB/s | SSD at 11.4 GB/s |
|---|---|---|---|
| 5 s at 896×512 | no gain | no gain | no gain |
| 10 s at 896×512 | no gain | 315 → 275 s | 313 → 274 s |
| 5 s at 1280×720 | no gain | 328 → 285 s | 326 → 284 s |
| four prompts, 5 s at 896×512 | 543 → 525 s | 532 → 499 s | 527 → 495 s |

[Time estimate](time-estimate.md) calculates it for your PC. A clip that is computed [in pieces](../your-pc.md#how-the-nodes-use-your-memory) always gets full attention.

## Steps

1. Open the workflow and press Run. `method` in *MAGI-2 Home Attention* is `full`, so this clip has full attention.
2. Set `method` to `spark`. Leave the rest as it is.
3. Press Run again and compare the two clips.

In a workflow of your own, the node goes between *Load Model*, or *Load LoRA*, and the sampler.

## Settings that matter

| Setting | What to do |
|---|---|
| `method` | `spark` keeps a fixed share of the pairs. `sol` and `spark adaptive` keep more or fewer, by `tau`. We have not judged a clip with `spark adaptive` |
| `keep` | For `spark`. Lower is faster and further from full attention. We judged 0.3, the default |
| `tau` | For `sol` and `spark adaptive`. Higher is faster and further from full attention. We judged `sol` at 0.9, the default |
| `first_step` | Keep 7. The first steps decide what happens in the clip: in our tests with cheaper attention there, an action happened twice. With 6 steps, set it to 2 or 3, or the node does nothing; we have not judged such clips |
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

- **No time is saved.** The SSD sets the pace, or the clip is computed in pieces.
- **The clip stops because the card is full.** With Spark or Sol, a clip that has begun cannot go on in pieces. Set `method` to `full`, or make the clip smaller or shorter.
- **Something small is missing or different.** Raise `keep`, or go back to `full`.
- **"This version of comfy_kitchen has no Sol-Attn and Spark-Attn for this card."** Update ComfyUI.
