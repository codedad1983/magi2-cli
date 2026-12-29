Cheaper attention, between *Load Model* or *Load LoRA* and the sampler. Experimental. It changes the picture a little, and can change what happens. Without this node, and with `method` on full, every token meets every other token.

It is faster only when the card, not the SSD, sets the pace: long or large clips, or experts in RAM. *Time Estimate* counts it. Tested on an RTX 5090 only. It needs a current ComfyUI. Sound and text always use full attention.

A clip that is computed in pieces gets full attention. With this node on, a clip doesn't change to pieces when the card gets full: after the `retries` of *Load Model*, it stops with an error.

- **`method`** (default full): sol compares the blocks of 64 tokens that score high one by one, and the others by their mean. spark groups similar tokens first. spark adaptive groups them and chooses by `tau`
- **`tau`** (default 0.9): for sol and spark adaptive. Higher: fewer exact pairs, so faster and further from full attention. We judged sol at 0.9, and no clip with spark adaptive
- **`tau_noise`** (default 0): `tau` at pure noise; it rises to `tau` as the noise falls. 0: `tau` in all steps
- **`keep`** (default 0.3): for spark, the share of the blocks that stay exact. We judged 0.3
- **`extra_tokens`** (default 256): for sol, single tokens that stay exact beside the blocks
- **`first_step`** (default 7): the steps before it use full attention. They decide what happens in the clip: our cheaper attention changed actions there. With 6 steps, set it to 2 or 3, or this node does nothing; we have not judged such clips
- **`last_step`** (default 10000): the steps after it use full attention
- **`full_layers`** (default 0, 1, 38, 39): layers from 0 to 39 that always use full attention. Ranges work: `0-3, 36-39`
- **`model`** (wire): from *Load Model* or *Load LoRA*
