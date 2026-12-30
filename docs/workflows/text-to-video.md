# Text to video

A prompt becomes a clip with sound. Start here.

**File:** `magi2_home_t2v.json`

## Steps

1. In ComfyUI, open *Templates*, then *ComfyUI-MAGI2-Mamad*, then *Text to video (start here)*.
2. Write your prompt in *MAGI-2 Home Text Encode*.
3. Press Run.

**As a simple form:** at the top left, change from *Graph* to *App*.

## The prompt

Write what happens, one thing after the other. Then write what the camera does and what one hears. Put speech in quotation marks. This prompt made the [fox](../../samples/README.md#fox-in-the-snow):

> A red fox crosses fresh snow in morning light. The camera tracks its paws. Snow crunches with each step.

`{day|night}` picks one of the words at random. [Write a prompt](../prompts.md) has the full order, speech, several scenes and five prompts to copy.

## Settings that matter

| Setting | Node | What to do |
|---|---|---|
| `seconds` | *Empty Latent* | Start with 5. [The longest clip for your card](../your-pc.md#the-longest-clip) |
| `width`, `height` | *Empty Latent* | 896 and 512. 640 and 368 are faster, but small faces break. [1280 and 720](720p.md) give more detail. For an upright clip, swap them |
| `seed` | *Sampler* | Another number gives another clip. Try a few before you change the prompt |
| `steps` | *Sampler* | 16. For half the time, use [8 with a LoRA](lora-8-steps.md) |

[All settings](../reference/settings.md)

[All workflows](../workflows.md): 25 fps, tall for phones, a still picture and more.

## Time

5 seconds at 896×512 took 2 min 4 s on an RTX 5090 and 3 min 45 s on an RTX 4090. [More cards](../your-pc.md#your-card)

## The preview

After every step, the sampler plays the clip as it is so far, several clips side by side. The picture is small and soft.

For a sharper one, put [lighttaew2_2.safetensors](https://huggingface.co/lightx2v/Autoencoders/blob/main/lighttaew2_2.safetensors) (46 MB) in `models/vae_approx` and restart ComfyUI.

To switch it off, set *Live preview method* in ComfyUI's settings to `none`.

## Example

[Station](../../samples/README.md#station), [fox](../../samples/README.md#fox-in-the-snow) and [moose](../../samples/README.md#the-same-at-896512)

## Problems

- **A fast turn breaks.** Try another seed, or describe a slower movement.
- **Writing is misspelled.** Leave signs and labels out of the prompt.
- **Something happens although the prompt forbids it.** Try another seed.
