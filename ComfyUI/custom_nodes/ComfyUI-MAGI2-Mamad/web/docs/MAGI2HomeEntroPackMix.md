Weights in the size you want, put together from the five sizes of Alissonerdx's EntroPack. Experimental.

1. Enter `gb`.
2. Press *Download*. It goes on where it stopped, and every part is checked.
3. Choose the mix in *Load Model*: `entropack_…b_mix_…`.

Then you don't need this node any more. Press *Run* on it to see how many bits each layer gets.

- **`gb`** (default 160): how large the weights may be, 114 to 213 GB. Every step reads all of them, from RAM or from the SSD: smaller is faster, larger more precise
- **`more_bits_for`** (default outer layers first): where the GB go that are left when every layer has the same size. The first and last layers are a rule of thumb, not a measured choice. same for all layers: they stay unused
- **`layers`** (advanced, default empty): your own choice for single layers, such as `2-6:3.4, 33-37:3.4`. The others get the largest size that still fits. Layers 2 to 37, sizes 1.7, 2, 2.3, 3 and 3.4

Parts of an EntroPack folder that is on the same drive already are used again, without taking space twice. Before you delete the old folder: the mix keeps its files.
