What does this setting do? One Run makes everything behind this node once for every value. *MAGI-2 Home Compare Clips* shows the results, each with its value as its name. Example: `magi2_home_try_values.json`.

1. Connect `value` to any setting of any node: `strength_model`, `steps`, `cfg`, `sampler_name`, `seed`, a prompt. ComfyUI's own nodes work too.
2. Write the values.
3. The line below shows the number of clips and the time they take. Press Run.

Two of these nodes make a grid with every combination. What doesn't depend on a value, such as the text encoder, runs once. Add a value later, and only its clip is made, as long as ComfyUI still has the others.

Each clip is saved as soon as it is done: by your own save node, or in `output/video/Try Values`.

- **`values`**
  - `0.4, 0.6, 0.8` or `euler, lcm`: with commas. Part of a name is enough if only one choice has it
  - `1-4`: 1, 2, 3, 4
  - `0.2-0.8:0.2`: 0.2, 0.4, 0.6, 0.8
  - `on, off`: for a switch
  - `all`: every choice of a menu
  - Values that hold commas, such as prompts: one per line
- **`place`** (advanced, default auto): with two of these nodes, whether the values become columns or rows. auto: columns for the first node, rows for the second
