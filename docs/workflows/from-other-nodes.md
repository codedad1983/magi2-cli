# Workflows made for other MAGI-2 nodes

You open a workflow or a video from somebody who uses [MAGI-2-ComfyUI](https://github.com/alisson-anjos/MAGI-2-ComfyUI) by Alissonerdx, darkshark's MAGI-2 or [ComfyUI-MAGI2Wrapper](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper) by mesmerlord, and its nodes are red. You don't need to install them.

## Steps

1. Drop the file on ComfyUI.
2. Press **Use MAGI-2 Mamad's nodes** in the notice at the edge of the page. Later: menu *MAGI-2*, *use our nodes in this workflow*.
3. The workflow opens in a new tab with our nodes, your values and the wires. The original stays open.
4. Read the note above it: it lists what is different. Files are missing? Press *Download* in *Load Model*.

## What becomes what

- Prompt, seed, steps, size, length, LoRA and references stay as they were. The clip is another one: the packs compute differently.
- Weights that you don't have become `auto`: the ones that you do have.
- *Hardware Advisor*, *Memory & Swap* and *Block Swap* go away. *Load Model* finds these values by itself, and a number of GB of RAM is kept.
- *Spark*, *Sol Sparse*, *SageAttention* and *Flash H8* become the node [Attention](attention.md).
- *grow* and *Small Start* become [Small Steps](small-steps.md), *Refiner* becomes [our Refiner](refiner.md), *EntroPack Builder* becomes *EntroPack Mix*.
- LatentFlow weights stay: the folder `lf_progressive` in *Load Model*, the bits in `bits` of the sampler. `tile_size` goes to *Decode*.
- Clips of more than 30 s from *Long Video* have no counterpart: set `seconds` in *Empty Latent*, and add more with [Continue Clip](continue.md).

To keep both packs and connect their nodes: [With other MAGI-2 nodes](other-packs.md)
