# What does this setting do?

*Try Values* makes a clip once for every value you write, in one Run. The clips play side by side, each with its value as its name.

**In *Templates*:** *MAGI-2 One setting, several values*, or the file `magi2_home_try_values.json`: three clips of 3 seconds at 640×368, with the LoRA at strength 0.4, 0.6 and 0.8.

## Steps

1. Connect `value` of *Try Values* to a setting of any node, also of ComfyUI's own: `strength_model`, `steps`, `cfg`, `sampler_name`, `seed`, a prompt.
2. Write the `values`.
3. The line below shows the number of clips and the time.
4. Press Run.

## Values

| You write | You get |
|---|---|
| `0.4, 0.6, 0.8` | these three |
| `1-4` | 1, 2, 3, 4 |
| `0.2-0.8:0.2` | 0.2, 0.4, 0.6, 0.8 |
| `euler, lcm` | these choices of a menu. Part of a name is enough if only one choice has it |
| `all` | every choice of a menu |
| `on, off` | a switch both ways |
| one per line | prompts, and other values with commas |

## Two settings at once

Connect a second *Try Values* to another setting: you get every combination, one setting in columns, the other in rows. `place` swaps them.

## One more value

Write it beside the others and press Run: only its clip is made, as long as ComfyUI still has the others. What doesn't depend on a value, such as reading the prompt, runs only once anyway.

## Where the clips are

Each clip is saved as soon as it is done: by your own save node, with the value in the file name, or in `output/video/Try Values`.

The video with all of them comes from [*Compare Clips*](compare.md). Names that you write there stay.
