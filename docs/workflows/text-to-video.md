# Text to video

A prompt becomes a clip with sound, in 16 steps: the best quality. For less time or a longer clip, use [the main workflow](main.md).

**In *Templates*:** *MAGI-2 Text to video, 16 steps*, or the file `magi2_home_t2v.json`

## Steps

1. In ComfyUI, open *Templates*, search for *magi* and open the workflow. If files are missing, press *Download* in *Load Model*.
2. Write your prompt in *Text Encode*.
3. Press Run.

**As a simple form:** at the top left, change from *Graph* to *App*.

## Fast, Good or Best

**In *Templates*:** *MAGI-2 Fast, Good or Best*, or the file `magi2_home_quality.json`

*Choose Quality* sets the steps and the LoRA. Its menu shows how long your clip takes on your PC:

| | Steps | |
|---|---|---|
| *Fast* | 8, the first 6 smaller | a little softer. Helps with large clips and slower cards; if it saves nothing, the node says so |
| *Good* | 8 | 1 min 24 s for 5 seconds at 896×512 on an RTX 5090 |
| *Best* | 16 | the most detail. 2 min 4 s for the same clip |

## As one block

MAGI-2 in a single node, for your own workflows. Press N, open *Comfy Blueprints*, then *MAGI-2 Home*, click a block and click on an empty place:

| Block | You give | You get |
|---|---|---|
| *MAGI-2 Text to Video* | a prompt | a clip |
| *MAGI-2 Picture to Video* | a picture and a prompt | a clip that starts with it |
| *MAGI-2 References* | up to three pictures, videos or sounds, and a prompt that names them | [a clip that follows them](references.md) |
| *MAGI-2 Continue Clip* | a clip, and what happens next | [the whole clip, old part and new](continue.md) |
| *MAGI-2 Improve Clip* | a clip, and the clip as it should be; a painted area, if you like | [cleaner detail or a larger size](improve.md) |
| *MAGI-2 Refine* | a clip from any program, and its prompt | [about twice the size, twice the frames](refiner.md) |

Connect `video` to *Save Video*. `quality` is Fast, Good or Best. To see and change what is inside, click the icon at the top right of the block.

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
| `steps` | *Sampler* | 16. For less time, use [8 with a LoRA](lora-8-steps.md) |

[All settings](../reference/settings.md)

[All workflows](../workflows.md): 25 fps, tall for phones, a still picture and more.

## Time

5 seconds at 896×512 took 2 min 4 s on an RTX 5090 and 3 min 45 s on an RTX 4090. [More cards](../your-pc.md#your-card)

## The preview

After every step, the sampler plays the clip as it is so far, several clips side by side. The picture is small and soft.

For a sharper one, it needs a small decoder by lightx2v. *Download* in *Load Model* brings it with the other files. If you have those already, run `download.py --preview`, or put [lighttaew2_2_v2.safetensors](https://huggingface.co/lightx2v/Autoencoders/blob/main/lighttaew2_2_v2.safetensors) (46 MB) in `models/vae_approx` and refresh the page.

To switch it off, set *Live preview method* in ComfyUI's settings to `none`.

## Example

[Station](../../samples/README.md#station), [fox](../../samples/README.md#fox-in-the-snow) and [moose](../../samples/README.md#the-same-at-896512)

## Problems

- **A fast turn breaks.** Try another seed, or describe a slower movement.
- **Writing is misspelled.** Leave signs and labels out of the prompt.
- **Something happens although the prompt forbids it.** Try another seed.
