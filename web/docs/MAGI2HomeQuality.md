Fast, Good or Best, with the time that your clip takes on this PC. Put it between *Load Model* and the sampler, and connect both `model` and `steps`.

| `quality` | Steps | LoRA | Size of the steps |
|---|---|---|---|
| Fast | 8 | yes | the first 6 at three quarters of the width and height |
| Good | 8 | yes | full |
| Best | 16 | no | full |

Fast is a little softer. It saves time with large clips and slower cards, and none if the PC mostly waits for the SSD: the node says so. If the LoRA is missing, press *Download* in *Load Model*.

- **`model`** (wire): from *Load Model*, *Load LoRA* or *Attention*
- **`quality`** (default Good): the choice. Size and length stay yours, in *Empty Latent*
- **`vae`** (wire): the Wan 2.2 VAE. Fast needs it to enlarge the clip after the smaller steps. Without it, all steps have the full size
- **`steps`** (advanced, default 0): 0 takes the number from the table
- **`small_steps`** (advanced, default -1): how many steps, from the first on, are smaller. -1: as in the table
- **`lora_name`**, **`strength_model`** (0.8), **`skip_layers`** (0,1), **`first_step`** (5) (advanced): the LoRA for Fast and Good, as in *Load LoRA*. Best uses none

Outputs: `model` and `steps`, both for the sampler.
