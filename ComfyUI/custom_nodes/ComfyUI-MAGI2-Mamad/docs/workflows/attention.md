# Cheaper attention

*Attention* makes large and long clips faster. Full attention compares every part of the clip with every other; Mamad-Attn, Spark and Sol leave most of these pairs out. **Experimental, off by default:** they change the picture a little and can change what happens.

**In *Templates*:** *MAGI-2 Cheaper attention for long clips*, or the file `magi2_home_attention.json`

## Does it help on my PC?

Only when the card, not the SSD, sets the pace: if `card waited for the SSD` in the [report](../reference/report.md) is near 0. [Time estimate](time-estimate.md) calculates it for your PC. For an RTX 5090 limited to 24 GB, with 32 GB of RAM and Spark, by calculation:

| Clip | SSD at 3.5 GB/s | SSD at 7 GB/s |
|---|---|---|
| 5 s at 896×512 | no gain | no gain |
| 10 s at 896×512 | no gain | 315 → 275 s |
| 5 s at 1280×720 | no gain | 328 → 285 s |

## Steps

1. Open the workflow and press Run. `method` in *Attention* is `full`, so this clip has full attention.
2. Set `method` to `mamad 0.7`.
3. Press Run again, and compare the two clips.

In your own workflow, *Attention* goes between *Load Model*, or *Load LoRA*, and the sampler.

## Settings that matter

The node sets everything but `method` by itself. *More settings* shows what the chosen method uses:

| Setting | What it does |
|---|---|
| `method` | `mamad 0.7` is our own, for RTX 50. `mamad 0.5` is the older version, so saved workflows give the same clip (in API files it is written `mamad`). `spark` and `sol` need a current ComfyUI |
| `first_step` | The steps before it have full attention. Automatic: 7 of 16, or 4 of 8. 1 saves more time, but the first steps decide what happens, so the clip will differ more |
| `keep` | For `spark`, automatic 0.3. Lower: faster, further from full attention |
| `nearby_seconds` | Faster, for clips of 10 to 30 seconds: in the second half of the steps, each moment sees only the seconds around it. Try 4. 0: off. Experimental |
| `tau` | For `sol` and `spark adaptive`, automatic 0.9. Higher: faster, further from full attention |

[All settings](../reference/settings.md#magi-2-home-attention)

## Mamad-Attn

Our own method, `mamad 0.7`: tokens are grouped, and in every step each group picks the single tokens that matter most to it and compares them exactly, about 1 in 5 pairs. The rest counts through averages. Sound, text and references always see everything, and the first frame gets more pairs than the rest.

- **Speed:** on an RTX 5090, for 5 seconds of video at 1280×720, attention takes 4.5 s per step, full attention 9.3 s, and `mamad 0.5` 5.2 s. Attention is only a part of each step, so the whole clip gains less.
- **Cards:** RTX 50 for now. RTX 30 and 40 use version 0.6 by themselves. The report names the version. On older cards it is much slower than full attention.
- **Long clips:** 0.7 computes clips of up to 5 seconds at 12.5 fps and up to 1280×720. Longer or larger ones, those with many references, and those computed in [pieces](../your-pc.md#how-the-nodes-use-your-memory), use version 0.5 by themselves.
- **Check:** in every clip, the first result is compared with full attention. If the error is above 30%, the clip gets full attention, and the report says so.

[Send us your clips and times](https://github.com/mamad8c/ComfyUI-MAGI2-Mamad/issues), above all if you see spots.

## Full attention from other packages

Experimental. These leave nothing out, like `full`. Choose one to compare with other MAGI-2 nodes, or to check a clip.

| `method` | Numbers | Needs |
|---|---|---|
| `flash (exact)` | 16 bits | nothing |
| `sageattention 2 (8-bit)` | 8 bits | `pip install "sageattention==2.2.0" --no-build-isolation`, compiled on your PC |
| `sageattention 3 (4-bit)` | 4 bits | RTX 50, Python 3.13 or newer, and [this package](https://github.com/thu-ml/SageAttention/tree/main/sageattention3_blackwell). Further from `full` |
| `kitchen (8-bit)` | 8 bits | a current ComfyUI |

Install packages with ComfyUI's own Python. Before the clip, the node compares the package with exact attention on this card. If the package is missing or wrong, the clip gets `full`, and the report says why.

One layer of a large clip (61,700 tokens) on an RTX 5090: `full` 0.205 s, `kitchen (8-bit)` 0.207 s, `flash (exact)` 0.577 s.

## What we saw

5 seconds, RTX 5090, 16 steps, cheaper attention from step 7, one seed:

| Scene | Attention | Time | Result |
|---|---|---|---|
| Moose, 896×512, SSD at 3.5 GB/s | full | 6 min 56 s | right |
| | Spark | 6 min 45 s | right, tiny differences |
| Dancer, 1280×720 ¹ | full | 4 min 51 s | her turn reverses once |
| | Spark | 4 min 4 s | the same fault, 2% less fine detail |
| Chess, 896×512 ¹ | full | 2 min 14 s | right |
| | Spark | 1 min 58 s | right, one pawn is missing |
| | Sol | 1 min 55 s | right, but no moustache, lighter glasses, other chess pieces |

¹ Only the steps, without loading and decoding.

## Problems

- **Specks or spots with `mamad 0.7` or `mamad 0.5`.** Set `method` to `full`.
- **Something small is missing or different.** Raise `keep`, or set `method` to `full`.
- **No time is saved.** The SSD sets the pace, or the clip is small.
- **The clip stops because the card is full.** Set `method` to `full`: the clip can then go on in pieces.
- **"This version of comfy_kitchen has no Sol-Attn and Spark-Attn for this card."** Update ComfyUI.
