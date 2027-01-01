# Shortcuts: speed before quality

*Shortcuts* lets some steps take results of an earlier step instead of computing them again. Fine details and small movements suffer. **Experimental, off by default.**

## Steps

1. Put *MAGI-2 Home Shortcuts* between *Load Model*, or *Load LoRA*, and the sampler.
2. Choose a `shortcut`.
3. Press Run. The [report](../reference/report.md) names the steps that took one.

## Which one?

| `shortcut` | What is not computed | Of 16 steps | Of 8 steps | RAM ¹ | Time, 16 steps ² |
|---|---|---|---|---|---|
| `off` | — | — | — | — | 4 min 7 s |
| `balanced` | the experts. Attention and sound are still computed in every step | 5, 7, 9, 11, 13, 15 | 5, 7 | 9.3 GB | 3 min 35 s |
| `fast` | 36 of 40 layers, sound included, if the clip has hardly changed | at most 5, 7, 9, 11, 13 | at most 5 | 1.7 GB | from 3 min 7 s |
| `turbo` | the same, with more change allowed | at most 4, 5, 7, 8, 10, 11, 13, 14 | at most 4, 5 | 1.7 GB | from 2 min 28 s |

¹ For 5 s at 896×512. It grows with the size and length of the clip, and less is left for the experts. ² By calculation, for an RTX 5090 with 60 GB of free RAM and an SSD at 3.5 GB/s. [Time estimate](time-estimate.md) calculates it for your PC.

Measured with `balanced`: 10.1 s per step instead of 13.9 s, for 3 s at 896×512 in 16 steps on an RTX 5090 with 32 GB of RAM.

- A step with a shortcut reads nothing from the SSD.
- **Little RAM, or a long clip:** `fast` or `turbo`.
- **4 steps:** nothing is left to skip.

Coming from Alisson's pack: `balanced`, `fast` and `turbo` follow the rules of its *Balanced*, *Fast* and *Turbo*.

## Works with

References, several clips at once, cfg, LoRA, cheaper attention, ComfyUI's samplers, and going on after a stop. With [Small Steps](../reference/settings.md#magi-2-home-small-steps), the first step after a change of size is always computed.

Every step is computed in clips that are too large for the card and run in [pieces](../your-pc.md#how-the-nodes-use-your-memory), and in *Run Together*.
