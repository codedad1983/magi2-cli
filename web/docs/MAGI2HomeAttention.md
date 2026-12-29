Cheaper attention, between *Load Model* or *Load LoRA* and the sampler. Experimental. It changes the picture a little, and can change what happens. Without this node, and with `method` on full, every token meets every other token.

It is faster only when the card, not the SSD, sets the pace: long or large clips, or experts in RAM. *Time Estimate* counts sol and spark, not mamad yet. Tested on an RTX 5090 only. Sound and text always use full attention.

**mamad** is Mamad-Attn, our own: it compares about 1 in 5 pairs exactly, chosen token by token; the rest counts through averages. Judged in two scenes so far, one of them a scene it was tuned on: if you see specks or dark spots, use full. On an RTX 5090, it is faster than full attention from 1056×608 at 5 seconds, or 896×512 at 10 seconds, if the card does not wait for the SSD. RTX 30, 40 and 50 use our own kernels. We tested all three sets on an RTX 5090, and have no times from an RTX 30 or 40 yet. Older cards use plain PyTorch, much slower than full attention. Clips with references, several clips at once and `cfg` above 1 get full attention.

**sol** and **spark** need a current ComfyUI. With them, a clip doesn't change to pieces when the card gets full: after the `retries` of *Load Model*, it stops with an error.

A clip that is computed in pieces always gets full attention.

- **`method`** (default full): mamad chooses single tokens to compare exactly. sol does so with the blocks of 64 tokens that score high. spark groups similar tokens first. spark adaptive groups them and chooses by `tau`
- **`tau`** (default 0.9): for sol and spark adaptive. Higher: fewer exact pairs, so faster and further from full attention. We judged sol at 0.9, and no clip with spark adaptive
- **`tau_noise`** (default 0): for sol and spark adaptive, `tau` at pure noise; it rises to `tau` as the noise falls. 0: `tau` in all steps
- **`keep`** (default 0.3): for spark, the share of the blocks that stay exact. We judged 0.3
- **`extra_tokens`** (default 256): for sol, single tokens that stay exact beside the blocks
- **`first_step`** (default 0): the steps before it use full attention. 0: auto. mamad then starts in step 1; sol and spark in step 7 of 16, 4 of 8 or 3 of 6. The first steps decide what happens in the clip, and sol and spark changed actions there. We have not judged them with 6 steps. Workflows saved before 2.3.0 keep their 7: set it to 0 for mamad
- **`last_step`** (default 10000): the steps after it use full attention
- **`full_layers`** (default 0, 1, 38, 39): layers from 0 to 39 that always use full attention. Ranges work: `0-3, 36-39`
- **`model`** (wire): from *Load Model* or *Load LoRA*
