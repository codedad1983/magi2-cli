Makes long or large clips faster. Experimental. MAGI-2 compares every part of a clip (token) with every other, which is called attention; this node leaves out the comparisons that matter least. It changes the picture a little, and can change what happens. Without this node, and with `method` on full and `nearby_seconds` at 0, nothing is left out.

Choose `method`; the node sets the rest, and the report shows what it used. *More settings* shows the inputs that the method uses. Values that you set stay, also hidden ones and those in saved workflows. If something runs differently from what you chose, the first lines of the report say CHANGED and why.

It is faster only when the card, not the SSD, sets the pace: long or large clips, or experts in RAM. *Time Estimate* counts it. Sound and text always use full attention.

- **mamad 0.7**, our own, for RTX 50: compares about 1 in 5 pairs exactly, chosen token by token in every step; the rest counts through averages. Sound, text and references are always exact, and the first frame gets more pairs than the rest. Clips of more than 5 seconds at 12.5 fps, larger than 1280×720 or computed in pieces use version 0.5 instead. Version 0.6 runs on RTX 30 and 40, in very small clips, and when the card has no room for 0.7. The report says so. On older cards it is much slower than full attention. If you see specks or dark spots, use full
- **mamad**: version 0.5, for RTX 30, 40 and 50. Saved workflows keep it and give the same clip
- **sol**, **spark** and **spark adaptive** need a current ComfyUI. Parts of references can be left out. A clip that is computed in pieces gets full attention, and a clip that has begun cannot change to pieces when the card gets full: after the `retries` of *Load Model*, it stops with an error
- **flash (exact)**, **sageattention 2 (8-bit)**, **sageattention 3 (4-bit)** and **kitchen (8-bit)** leave nothing out: another package computes full attention, in all steps and layers. If the package is missing, the clip gets our own full attention, and the report gives the command to install it. In pieces, too, our own computes

- **`model`** (wire): from *Load Model* or *Load LoRA*. The output goes to the sampler
- **`method`** (default full): mamad 0.7 chooses single tokens to compare exactly. sol does so with the blocks of 64 tokens that score high. spark groups similar tokens first and keeps a fixed share of the blocks. spark adaptive groups them and chooses by `tau`.
- **`tau`** (advanced, default 0): for sol and spark adaptive. Higher: fewer exact pairs, so faster and further from full attention. 0: automatic, 0.9. For a real 0, type 0.01
- **`tau_noise`** (advanced, default -1): for sol and spark adaptive, `tau` at pure noise; it rises to `tau` as the noise falls. 0: `tau` in all steps. -1: automatic, 0
- **`keep`** (advanced, default 0): for spark, the share of the blocks that stay exact. Lower: faster and further from full attention. 0: automatic, 0.3
- **`extra_tokens`** (advanced, default auto): for sol, single tokens that stay exact beside the blocks. auto: 256
- **`first_step`** (advanced, default 0): the steps before it use full attention. 0: automatic, step 7 of 16, 4 of 8 or 3 of 6; step 1 with the four that leave nothing out. The first steps decide what happens in the clip. 1: more speed, but the clip will differ from the one with full attention.
- **`last_step`** (advanced, default 10000): the steps after it use full attention. 10000: none
- **`full_layers`** (advanced, default auto): layers from 0 to 39 that always use full attention. Ranges work: `0-3, 36-39`. Empty: none, except with mamad, where 0, 1, 38 and 39 always do. auto: the method chooses, and the report shows which
- **`nearby_seconds`** (default 0): for clips longer than 30 seconds, also with `method` on full. In the second half of the steps, each moment of the picture sees only so many seconds before and after it, and all sound, text and references. There it takes the place of `method`. Lower: faster. 0: off. -1: automatic, 4 in clips longer than 30 seconds, off in shorter ones
