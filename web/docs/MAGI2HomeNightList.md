Experimental. Makes many clips from a list. It uses the workflow around it, and every row becomes its own file. No wires needed.

1. Paste one prompt per line, or a table from a spreadsheet, or drop a `.txt` or `.csv` file here.
2. Below you see how many clips it makes, how long they take and how much space they need.
3. Press **Start the list**. You can close the page.

If a row fails, the next one begins. After a crash or a restart of ComfyUI, the list goes on by itself.

- **`list`**
  - One prompt per line. For prompts of several lines, write a line `---` between them.
  - Or a table with names in its first line: `prompt`, `seed`, `seconds`, `size`, `picture`, `video`, `sound`, `name`.
  - Any setting of the workflow can be a column too, such as `steps`. If several nodes have it, write the node's title first: `Load LoRA.strength_model`.
  - An empty cell keeps the workflow's own value.
  - Pictures: write the file name, and drop the files onto this node.
- **`folder`** (default Night list): the folder in ComfyUI's `output` for the clips. The files are called `001 name`, `002 name`, or begin with the first words of the prompt
- **`together`** (advanced, default 1): so many clips share one Run if only their prompts differ, and the weights are read from the SSD once for all of them. This needs more of the card's memory. If a shared Run fails, its clips are made one by one

**Pause** lets the running clip finish. ComfyUI's own cancel button ends the running clip and pauses the list; *Go on* makes that clip again.

The list with its prompts and the workflow stays in `magi2_night_list.json` in ComfyUI's user folder until you press **Close the list** or start another one. The clips stay.
