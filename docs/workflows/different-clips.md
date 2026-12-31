# Clips with different settings in one run

*Run Together* makes several clips at the same time, each with its own prompt, size, length, steps, seed, sampler and LoRAs. They share the reading from the SSD. If only prompts or seeds differ, use [Several clips in one run](several-clips.md).

**In *Templates*:** *MAGI-2 Clips with different settings*, or the file `magi2_home_generations.json`: 5 seconds at 896×512 and 8 seconds at 640×368

## Steps

1. Write the two prompts and change what you like.
2. To add a clip, copy a *Generation* with its prompt and latent, paste with Ctrl+Shift+V, which keeps the wires, and connect it to *Run Together*.
3. Press Run. If one clip fails, the others go on, and the report says why.

## In your own workflow

1. Add one *Generation* per clip, each with its own *Empty Latent* and *Text Encode*.
2. Connect all of them to *Run Together*, and its `latents` to one *Decode*.

| Node | Inputs like |
|---|---|
| *Generation* | *KSampler* |
| *Generation (Advanced)* | *KSampler (Advanced)*, with bits, shifts, `noise`, `sampler` and `sigmas` |
| *Generation (Custom)* | *SamplerCustomAdvanced*, with *for KSampler* |

The memory settings of the first clip's *Load Model* count for all. Clips with another model file run after the others.

## Settings that matter

`at_once` in *Run Together*, advanced. 0: as many clips at the same time as are fastest and fit on the card. When one is finished, the next one starts.

[All settings](../reference/settings.md#magi-2-home-run-together)

## Time

Two clips, 5 seconds at 896×512 and 3 seconds at 640×368, read 28% less from the SSD together than one after the other.

## The same clip as alone?

Yes, with three exceptions, where a clip can differ a little:

- What all clips need does not fit in memory. The report says so.
- The sampler is *dpm_adaptive*.
- `bits` is `rise`.

## Problems

- **"The card ran out of memory. Set at_once to a smaller number, or choose smaller or shorter clips."** Set `at_once` to 1 to compute one after the other.
