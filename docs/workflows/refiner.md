# 1920×1088 at 25 fps

The refiner redraws a finished clip in one more step, about twice as large and with twice the frames: 896×512 at 12.5 fps becomes 1920×1088 at 25 fps. The sound stays.

**File:** `magi2_home_refiner.json`

## Steps

1. Download [magi2_refiner_int8_convrot.safetensors](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/4b2635dd015e0e0d448cc88b98e4cde8fdf4ee07/magi2_refiner/magi2_refiner_int8_convrot.safetensors) (7.0 GB) into `models/diffusion_models/magi2_refiner`.
2. Download [adapters.pt](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/4b2635dd015e0e0d448cc88b98e4cde8fdf4ee07/loras/refiner_w1t7_1step_r128/adapters.pt) (1.2 GB) into `models/loras/refiner_w1t7_1step_r128`.
3. Open the workflow and press Run.

In your own workflow, connect *MAGI-2 Home Refiner* between the sampler and *Decode*, and the text to its `positive`.

## Settings that matter

| Setting | What to do |
|---|---|
| `size` | *about 2.1 times*: the sizes that the refiner learned. *2 times*: exactly twice |
| `seed` | Another seed draws other details |
| `noise`, advanced | 220. Less stays closer to the clip |
| `seconds_at_once`, advanced | 0: a long clip that doesn't fit on the card is refined in parts that overlap |

Start from 896×512 at 12.5 fps. A clip at 25 fps becomes 50 fps. [All settings](../reference/settings.md#magi-2-home-refiner)

## Time

5 seconds take 2 min 42 s on an RTX 5090, from Run to the finished MP4: 8 steps, the refiner (39 s) and the decoding (32 s). The refiner uses 10.4 GB of the card. Limited to 7.2 GB, it took 54 s: the clip's data then waits in RAM.

## Problems

- **A face changes.** The refiner redraws small and smeared faces. Lower `noise`, or start from a larger clip.
- **"The refiner was not found"** The files must lie in the folders of steps 1 and 2. Then refresh the page.

The refiner is a model by Sand.ai, the LoRA is by [gc558](https://huggingface.co/gc558/MAGI-2-preview-F1-Distill-RL-LoRAs). Alissonerdx converted the weights.
