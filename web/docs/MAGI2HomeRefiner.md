Makes a finished clip about twice as large and gives it twice the frames, in one step: 896×512 at 12.5 fps becomes 1920×1088 at 25 fps. The sound stays. Connect it between the sampler and *Decode*. Example: `magi2_home_refiner.json`.

It needs two files:

- [magi2_refiner_int8_convrot.safetensors](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/4b2635dd015e0e0d448cc88b98e4cde8fdf4ee07/magi2_refiner/magi2_refiner_int8_convrot.safetensors), 7.0 GB, in `models/diffusion_models/magi2_refiner`
- [adapters.pt](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/4b2635dd015e0e0d448cc88b98e4cde8fdf4ee07/loras/refiner_w1t7_1step_r128/adapters.pt), 1.2 GB, in `models/loras/refiner_w1t7_1step_r128`

Settings:

- **`samples`** (wire): from the sampler, also several clips
- **`positive`** (wire): the same text as for the sampler
- **`refiner`** (default auto): the file. auto: BF16 if it is there, otherwise INT8
- **`size`** (default about 2.1 times): the sizes that the refiner learned. 2 times: exactly twice
- **`seed`**: the random numbers of the details
- **`noise`** (advanced, default 220): how much is drawn anew. Less stays closer to the clip
- **`text`** (advanced, default plain prompt): the prompt is encoded once more, in the form that the refiner learned. as in the sampler: saves these seconds
- **`seconds_at_once`** (advanced, default 0): how many seconds of the clip are computed together. 0: the whole clip if the card has room, otherwise parts that overlap
