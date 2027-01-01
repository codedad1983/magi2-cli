Makes a finished clip about twice as large and gives it twice the frames, in one step: 896×512 at 12.5 fps becomes 1920×1088 at 25 fps. The sound stays. Connect it between the sampler and *Decode*. Example: `magi2_home_refiner.json`.

It needs two files: press *Download* in the node (8.2 GB). For the larger, unpacked version, choose BF16 there first.

- **`samples`** (wire): from the sampler, also several clips
- **`positive`** (wire): the same prompt as for the sampler
- **`refiner`** (default auto): the file. auto: BF16 if it is there, otherwise INT8
- **`size`** (default about 2.1 times): the sizes that the refiner learned. 2 times: exactly twice. same size: only twice the frames. 2560 x 1440 and 3840 x 2160: experimental, the clip keeps its shape
- **`seed`** (default 42): another number gives other fine details
- **`noise`** (advanced, default 220): how much is drawn anew. Less stays closer to the clip
- **`text`** (advanced, default plain prompt): the prompt is encoded once more, in the form that the refiner learned. as in the sampler: saves these seconds
- **`seconds_at_once`** (advanced, default 0): how many seconds of the clip are computed together. 0: the whole clip if the card has room, otherwise parts that overlap
- **`picture_parts`** (advanced, default 0): in how many overlapping parts the picture is computed. More need less RAM. 0: whole, and at 2560 x 1440 and 3840 x 2160 in parts if the RAM has no room
- **`one_step_lora`** (advanced, default auto): the LoRA with which one step is enough. auto: the one that *Download* brings. Others: in `models/loras`, with "refiner" in the name of the file or folder
- **`refine`** (default on): off, the clip passes through unchanged, for quick tries
