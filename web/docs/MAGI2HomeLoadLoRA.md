Between *Load Model* and the sampler. Several in a row are combined. The LoRA works beside the weights; nothing is converted.

**6 steps instead of 16:** `magi2_dmd2_v3_4-6step_WIP_g0042.safetensors` by Alissonerdx, a work in progress, from [their page](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/tree/main/loras). Best setting so far: `strength_model` 1, `skip_layers` 0,1,38,39, `steps` 6, euler. Alissonerdx's file of 29 December, 113 MB, already lacks these layers; the older one, 184 MB, needs them skipped.

It is a fast preview, below the quality of 16 steps. In two of three clips of a crowded station the actions were right, with darker shadows. A fast dance failed, and so did 4 steps in a crowd.

Below 10 steps, every expert gets at least 2 bits (`min_bits` in *Load Model*), because experts at 1 bit left coloured streaks.

- **`lora_name`**: a file from `models/loras` or `models/magi2/loras`. It costs 1.0 s per step (rank 32, 160 matrices, 5 s at 896×512, RTX 5090)
- **`strength_model`** (default 1): how strongly it works. 0 switches it off
- **`skip_layers`** (default empty): layers of the model, 0 to 39, that this LoRA leaves unchanged, such as `0,1,38,39` or `0-1,38-39`
- **`model`** (wire): from *Load Model* or another *Load LoRA*
