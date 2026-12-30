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

## Problems

- **The first clip on a rented machine takes much longer.** Loading can be slow there.
- **"Measuring needs 6 GB of free RAM and … GB of free memory on the card."** Wait until ComfyUI is idle, or close other programs.
