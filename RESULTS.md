# What worked and what failed

Two days of tests with MAGI-2, 28 and 29 December 2026, by mamad8 with Claude, Codex and Gemini, on an RTX 5090, an RTX PRO 4500 and an RTX PRO 6000. Unless noted, a clip is 5 s at 896×512, 12.5 frames per second, with sound, 16 steps. "Error" is the distance from the same calculation in 16 bits, on inputs from real clips.

## In these nodes

| What | Result |
|---|---|
| **Each expert in 1, 2 or 4 bits,** chosen from what the clip used one step earlier | At 1.58 bits on average, the picture error is that of 2 bits for every expert (14.7 against 14.5%) and the sound error is smaller (8.6 against 15.5%). A step reads 92 instead of 116 GB. Calculated on two prompts |
| **Trellis code,** fitted to real inputs | One layer at 2 bits: 11.8% picture error. Simple rounding: 40.8%, on other prompts |
| **The rest of the model in 8 bits** | With the experts at 2.25 bits, the whole model is closer to the 16-bit original than a common 4-bit file: picture 16 against 20%, sound 9 against 15% (two prompts, four steps each) |
| **Full attention in 8-bit math** | 56 ms per layer, about 1% error |
| **64 reads from the SSD at a time** | 3.7 GB/s, all that our SSD gives. With 16 at a time: 2.1 to 2.7 |
| **The full Wan 2.2 decoder** | 1 damaged face in 260 frames of 1280×720. The small decoder that comes with MAGI-2: 8 |

## Promising, not in these nodes

| What | Result | Why not |
|---|---|---|
| 15 steps at 640×368, then 1 at 1280×720 (4-bit weights) | 4 min per clip instead of 17.5, in batches on an RTX PRO 4500 | A blind judge told the two kinds apart in all six pairs: fast hair turns into a smooth disc |
| Cheaper attention with about 8% error | 30 s at 640×368: 18.5 instead of 28 s per step, with 4-bit math in the experts as well | A knight loses his helmet between two shots (one seed) |
| 4-bit math (NVFP4) in the experts | 30 s at 1280×720, one step: 13 instead of 20.5 s for the experts of 32 layers. The whole step takes about 150 s. 5 s clips: no gain | Small gain |
| 30 s in one pass at 448×256 | Five shots, five lines, each said once. 3 min 18 s for the 16 steps, with 116 GB of RAM | Not tried within 24 GB and 32 GB |

## Failed

| What | Result |
|---|---|
| 1.25 bits on average | People in the background change (one clip). 1 bit breaks both clips that we tried |
| 1 bit in the first steps, 3.45 in the last | The dancer's body breaks, at an average that is clean when spread evenly |
| Sparse attention with 20% of the keys (Sol), 1280×720 | A second press of the lever and a second ring (one seed) |
| 4-bit math in full attention | 14% error, or no faster than 8 bits |
| 4-bit math in the shared matrices | 10% error per matrix |
| Removing 64 of each 256 experts | Another person, another movement (one clip) |
| 4 experts per token instead of 8 | The sound comes 0.4 s late (one clip, 10 steps) |
| Enlarging a finished small clip with another model | Fast movement breaks up (one of two clips) |

## How we judged

By watching: does every action have a cause and happen once, does everybody stay the same person, is every line said once? Then stains, sharpness and sound. Many results rest on one scene and one seed. That can reject an idea, not prove one.
