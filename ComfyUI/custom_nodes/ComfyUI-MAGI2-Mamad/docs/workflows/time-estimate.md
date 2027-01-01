# Know the time before you start

*MAGI-2 Home Time Estimate* shows how long a clip will take on your PC, and what would make it faster.

**In *Templates*:** *MAGI-2 Know the time before you start*, or the file `magi2_home_time_estimate.json`

## Steps

1. Open the workflow and press *Measure this PC*, once. It takes about 10 seconds, the first time longer.
2. Read the time per clip.

You can also add the node to any workflow, without wires. It finds the sampler by itself.

## Try other settings

Type another size, length, number of clips or amount of RAM into the node, and the new time appears at once. Your workflow stays as it is until you press *Set in the workflow*.

*Clips at once* marks the number with the shortest time per clip. *Faster with* lists changes that would save time.

Finished clips make the estimate better, unless `keep_timings` in *Load Model* is off. Without *Measure this PC* it is a rough guess.

## What would help?

Open *What would help?* in the node, or click the time on a sampler.

- **More RAM, a faster or second SSD, another card, other weights:** each with the time of the clip in your workflow, the shortest first. *Nothing to gain here* means less than 5%.
- **A PC you don't have yet:** choose its card, RAM and SSD under *This PC*. The list and the best values then count for it.
- **Set the best values for this PC:** puts the memory settings of *Load Model* on auto if that is faster, and takes more detail where it costs no time. If the clip does not fit, it sets the largest that does. One line says what changed, *Undo* takes it back.

The times are calculated. A second SSD counts as the speed of both together and needs [a copy of the weights](../your-pc.md#a-slow-ssd).

## Problems

- **The first clip on a rented machine takes much longer.** Loading can be slow there.
- **"Measuring needs 6 GB of free RAM and … GB of free memory on the card."** Wait until ComfyUI is idle, or close other programs.
