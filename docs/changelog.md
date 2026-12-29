# Changelog

## 2.1.1

**Fixed**

- Several clips in one run with a LoRA stopped with an error before the first step, from several prompts and from several seeds
- With `min_bits` set by hand, several clips in one run were planned with a wrong amount of RAM

## 2.1.0

**New**

- RTX 30 and 40 cards, and workstation cards of these generations
- *MAGI-2 Home Sampler* and *Sampler (Advanced)*, with the settings and samplers of ComfyUI's *KSampler*
- Several clips in one run, from several prompts or seeds
- Clips with different settings in one run: size, length, steps, seed, sampler
- Alissonerdx's 4-bit and QTIP weights
- Reference pictures, videos and sounds
- A video for your own sound
- LoRA, without converting the weights. `skip_layers` leaves chosen layers unchanged
- *Time Estimate*
- A moving preview of the clip in the sampler
- When a node fails, a block for your report in ComfyUI's window
- A report of everything that is chosen automatically
- Messages appear on the page, with what to do
- One weights file instead of four
- Nodes of MAGI-2-ComfyUI and ComfyUI-MAGI2Wrapper fit

**Better**

- 1 GB of the card stays free during a clip (`keep_free_gb`)
- With little RAM, the first clip starts sooner: the prompt is encoded before the RAM is reserved
- The RAM limit of containers is respected, and the start is faster where their processors are limited
- Faster attention on RTX 50 cards
- No compiler and no Triton needed

**Changed**

- `bits` at `auto` no longer depends on the PC, so a seed repeats its clip on the same kind of card. For the old behaviour, enter `rise`

**Coming from version 1**

The pack has a new name: it was ComfyUI-MAGI2-Home. Delete its old folder in `custom_nodes`, install the pack as in the [README](../README.md#your-first-clip) and restart ComfyUI. The weight files stay where they are. Saved workflows keep working; their sampler is now called *MAGI-2 Home Sampler (old)*. The four older weight files work too: choose the 1-bit file as `model`.

## 1

Text to video and a first picture, on RTX 50 cards.
