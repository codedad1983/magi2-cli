# Many clips overnight

Experimental. *Night List* makes one clip after the other from a list of prompts or a table, with the workflow that you have open. After a crash or a restart it goes on by itself.

## Steps

1. Open any workflow that saves a clip, such as the main workflow. Set size, length and LoRA as usual.
2. Double-click the empty canvas, type `Night List` and add the node. It needs no wires.
3. Paste your list, or drop a `.txt` or `.csv` file onto the node.
4. The node shows the number of clips, the time and the space for the files. Press **Start the list**.

Run makes one clip, as without the node. Make one to try the settings before you start the list.

## One prompt per line

```text
A red fox runs through deep snow. Close to the ground. Soft steps.
A woman opens an old wooden door. It creaks. Warm light behind it.
```

Prompts of several lines: write a line `---` between them.

## A table

Copy it from a spreadsheet, with names in the first line:

| prompt | seed | seconds | size | picture | name |
|---|---|---|---|---|---|
| A red fox runs through deep snow. | 7 | 5 | 1280x720 | fox.png | fox |
| A woman opens an old wooden door. | | 8 | 720x1280 | | door |

- An empty cell keeps the value of the workflow.
- `picture`, `video` and `sound` are files in ComfyUI's `input` folder. Drop them onto the node to put them there. The workflow needs a *Load Image*, *Load Video* or *Load Audio* for them; the second one is called `picture 2`.
- Any setting can be a column: `steps`, `cfg`, `strength_model`. If several nodes have it, write the node's title first: `Load LoRA.strength_model`.
- With *Idea* in the workflow: a column `idea` holds one sentence per clip, and the prompt is written for each.
- The same row twice gives two clips, the second with the next seed.

## While it runs

The node shows what is done, running, waiting and failed, and when it will be finished.

- **A row fails:** the node says why, and the next one begins. *Repeat the failed ones* makes them again.
- **You close the page:** the list goes on.
- **ComfyUI crashes or is restarted:** 20 seconds after its start, the list goes on with the next clip that has no file. If ComfyUI ends twice during the same clip, the list marks that row as failed and goes on.
- **You need the card:** *Pause* lets the running clip finish. Your own Runs also come between two clips of the list.

## Clips that share a Run

Set `together` to 2 or more (under *More settings*): rows that differ only in their prompt are computed together, and the weights are read from the SSD once for all of them. How much that saves, and what changes: [Several clips in one run](several-clips.md). If a shared Run fails, its clips are made one by one. If you stop one of its clips, the others are called `001-004 clip 1` and so on.

## Where the clips are

In `output/Night list`, or in the `folder` that you write. `002 fox` is row 2. With *Save Clip*, which writes into `output` itself, the folder's name becomes the beginning of the file name. Drop a file onto the page, and it opens with the settings of its own row; clips that shared a Run open with all prompts of that Run.

From a script, or without a browser: [From the command line](make-clip.md).
