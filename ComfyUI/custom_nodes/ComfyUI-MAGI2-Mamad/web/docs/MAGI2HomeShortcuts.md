Experimental. For those who want speed before quality: some steps take results of an earlier step instead of computing them again. Connect it between *Load Model*, or *Load LoRA*, and the sampler. The first steps, which decide what happens, are always computed.

- **`shortcut`** (default off): what you give up for speed
  - `off`: nothing. The same clip as without this node
  - `balanced`: from step 5 on, every second step takes the experts' results of the step before and reads nothing from the SSD. 6 of 16 steps, 2 of 8. Needs the most RAM
  - `fast`: a step takes nearly everything from the step before, sound included, if the clip has hardly changed. At most every second step
  - `turbo`: like `fast`, but from step 4 on, up to two steps in a row, and with more change
- **`first_step`** (advanced, default 0): the first step that may take a shortcut. Lower: faster, but actions can change. 0: step 5, with turbo step 4
- **`last_step`** (advanced, default 0): the last step that may take a shortcut. 0: with balanced all but the last step, with fast all but the last 3, with turbo all but the last 2
- **`in_a_row`** (advanced, default 0): how many steps one after the other may take a shortcut before one is computed. 0: 1, with turbo 2
- **`change`** (advanced, default 0): for fast and turbo, how much the clip may have changed for a shortcut. Higher: more shortcuts, less exact. The log shows it for every step. 0: 0.065 with fast, 0.08 with turbo
- **`model`** (wire): from *Load Model* or *Load LoRA*
