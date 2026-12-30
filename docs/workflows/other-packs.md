# With other MAGI-2 nodes

For workflows that already use [MAGI-2-ComfyUI](https://github.com/alisson-anjos/MAGI-2-ComfyUI) by Alissonerdx or [ComfyUI-MAGI2Wrapper](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper) by mesmerlord.

**In *Templates*:** *MAGI-2 With the nodes by Alissonerdx*, or the file `magi2_home_with_magi2_comfyui.json`

## Steps

1. Install MAGI-2-ComfyUI, with its VAE file `Wan2.2_VAE.pth`.
2. Open the workflow and choose a picture in *Load Image*.
3. Press Run. Prompt and reference go through nodes of MAGI-2-ComfyUI, the clip is made by our sampler.

## What fits

| From the other packs | Into our nodes |
|---|---|
| encoded text | `positive` of our samplers |
| references | `references` of *Text Encode* and *Encode References* |
| encoded references | `ref_latents` of our samplers |
| encoded first picture | `first_frame` of *Empty Latent* |
| `samples` | *MAGI-2 Home Decode* |

| From our nodes | Into the other packs |
|---|---|
| encoded text | their samplers |
| `samples` | their decoders, and the *Refiner* of MAGI-2-ComfyUI. [Ours](refiner.md) reads the same files |

The `model` wires do not fit, but *MAGI-2 Home Load Model* opens [Alissonerdx's files](../weights.md).

## Problems

- **Red nodes when the workflow opens.** MAGI-2-ComfyUI is not installed.
- **"The text was encoded with references, but this sampler gets none."** Connect the encoded references to `ref_latents`.
