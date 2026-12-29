# ComfyUI-MAGI2-Home

Unofficial ComfyUI nodes for [MAGI-2](https://huggingface.co/sand-ai/MAGI-2), Sand.ai's model that makes video and sound together from text. It has 482 billion weights. These nodes run all of it on one RTX 50 card, within 24 GB of its memory and 32 GB of RAM.

**Text to video, with a first picture as an experiment. Linux and RTX 50 only. Non-commercial use only.**

[![A woman whispers to the camera while a moose walks past behind her](samples/moose.webp)](samples/moose.mp4)

*Click for the sound. Made with these nodes, within 24 GB of card memory and 32 GB of RAM. Generated with MAGI-2 (AI). Not made or endorsed by Sand.ai. [More clips, with prompts](samples/README.md).*

- **All 16 steps, full size, full attention.**
- **At least 1.58 bits per expert weight on average,** after a first step at 1 bit. The clip decides which experts it reads in 1, 2 or 4 bits. With a fast SSD the nodes read more, unless you set `bits` yourself.
- **The experts, 96% of the model, are read from the SSD while the clip is made.** They don't have to fit in RAM.

## Time

5 seconds at 896×512 with sound, from the queue to the finished MP4:

| Card | Card memory | RAM | SSD | Per step | Whole clip |
|---|---|---|---|---|---|
| RTX 5090 | 24 GB | 32 GB | 3.5 GB/s | 22.7 s | 6 min 42 s |
| RTX PRO 4500 | 24 GB | 30 GB | 11.6 GB/s | 14.8 s | 5 min 50 s |
| RTX 5090 | 32 GB | 96 GB | 3.6 GB/s | 8.3 s | 2 min 44 s |

Both cards have 32 GB. For 24 GB, another program held the rest. The last row kept 80 GB of experts in RAM and went through ComfyUI's own *KSampler*.

On the RTX 5090 the SSD sets the pace: at 1.58 bits a step needs about 90 GB of experts. With more RAM, part of them stays there. "Waiting for the SSD" in the log also counts some of the time in which the card computes.

## What you need

- An RTX 50 or RTX PRO Blackwell card with 24 GB or more. With 24 GB, close other programs that use the card.
- 32 GB of RAM
- An NVMe SSD with 360 GB free
- Linux, NVIDIA driver 580 or newer
- ComfyUI 0.50 or newer, PyTorch for CUDA 12.8 or newer

## Install

Open a terminal in the ComfyUI folder, with ComfyUI's Python environment active.

```bash
git clone https://github.com/mamad8c/ComfyUI-MAGI2-Home custom_nodes/ComfyUI-MAGI2-Home
cd models
hf download Mamad8/MAGI-2-experts-1-2-4-bit magi2_trunk_int8.safetensors magi2_experts_1bit.safetensors magi2_experts_2bit.safetensors magi2_experts_2bit_to_4bit.safetensors --local-dir diffusion_models
hf download Alissonerdx/MAGI-2-ComfyUI qwen3.5_27b_w4a8_int.safetensors --local-dir text_encoders
curl -L --create-dirs -o vae/wan2.2_vae.safetensors https://huggingface.co/Comfy-Org/Wan-2.2/resolve/main/split_files/vae/wan2.2_vae.safetensors
curl -L --create-dirs -o magi2/ear_vae.pyt https://huggingface.co/earlab/EAR_VAE/resolve/main/pretrained_weight/ear_vae_44k.pyt
```

| File | Folder in `models` | Size | Content |
|---|---|---|---|
| `magi2_experts_1bit`, `_2bit`, `_2bit_to_4bit` | `diffusion_models` | 299 GB | the experts |
| `magi2_trunk_int8` | `diffusion_models` | 19.3 GB | the rest of the model |
| `qwen3.5_27b_w4a8_int` | `text_encoders` | 18.3 GB | reads the text |
| `wan2.2_vae` | `vae` | 1.4 GB | makes the picture |
| `ear_vae.pyt` | `magi2` | 0.6 GB | makes the sound |

Put the experts on your fastest SSD. Links to another disk work.

Restart ComfyUI. Under *Templates*, choose *ComfyUI-MAGI2-Home* and one of the workflows: `magi2_home_t2v` for text, `magi2_home_i2v` to start from a picture. Write a prompt and press Run.

## Nodes

The defaults work as they are.

| Node | In | Out |
|---|---|---|
| **MAGI-2 Home Load Model** | the files, RAM to use | `model` |
| **MAGI-2 Home Text Encode** | prompt | `text` |
| **MAGI-2 Home Sampler** | `model`, `text`, settings. Optional: a first picture with the Wan 2.2 VAE, `sigmas` | video as a normal `LATENT`, `samples` with video and sound |
| **MAGI-2 Home Decode** | `samples`, the Wan 2.2 VAE | pictures, sound, frames per second |

**With ComfyUI's own nodes:** *MAGI-2 Home for KSampler* turns the model into a `MODEL`, a `CLIP` and a `VAE` for the sound. They work with *CLIP Text Encode*, *KSampler* (euler, simple, cfg 1), *Separate AV Latent*, *VAE Decode* and *VAE Decode Audio*. The negative prompt has no effect. The last two frames, which nearly stand still, stay in the clip. *MAGI-2 Home Empty Latent* sets size and length. The workflow is `magi2_home_ksampler`.

The sampler also takes the text and the first frame of [ComfyUI-MAGI2Wrapper](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper) and [MAGI-2-ComfyUI](https://github.com/alisson-anjos/MAGI-2-ComfyUI), for one prompt without references.

| Setting | Default | What it does |
|---|---|---|
| `width`, `height` | 896, 512 | size, in steps of 16 |
| `seconds`, `fps` | 5, 12.5 | up to 30 s, at 12.5 or 25 frames per second |
| `steps` | 16 | as in the original. Fewer is for quick tests |
| `quality` | balanced | the least bits per expert weight: *fast* 1.4 (judged in two scenes only), *balanced* 1.58, *best* 2.25. All read more when the SSD is fast enough |
| `ram_gb` | 0 | RAM for the experts, kept for the next clip unless RAM is short. 0: all that is free, minus room for the rest of the PC |
| `sigmas` (input) | | your own noise levels instead of `steps` and `video_shift` |
| *Advanced:* | | |
| `bits` | auto | auto: 1 bit in the first step, then `quality` or more, as fast as the SSD allows. Your own: `2.25` for all steps after the first, which takes 1, or a plan such as `1*1+2.25*15` |
| `video_shift`, `audio_shift` | 7, 3 | the noise schedule, as in the original |
| `trunk_layers` | -1 | how many of the 40 layers outside the experts stay on the card. -1: as many as fit |

### What the nodes decide by themselves

| What | Default | How to change it |
|---|---|---|
| Bits per step | 1 in the first step, then at least 1.58. More if the SSD and the RAM allow it, so the same seed can give another clip, even on the same PC. In our test, 3.05 bits took 8% longer per step than 1.58 | `quality` or `bits`. To repeat a clip, copy the plan from the log into `bits` |
| Bits per expert | 1, 2 or 4, by what each expert added in the step before | no setting |
| RAM | all that is free, minus 6 GB and room for the pictures, at most 140 GB. Kept for the next clip unless RAM is short | `ram_gb` |
| Card memory | as many of the 40 layers outside the experts as fit, then experts, with a margin left free | `trunk_layers`. No setting for the experts' share |
| Card memory runs out in the first two steps | up to 3 new tries, each with 2.5 GB less for the experts | any `trunk_layers` other than -1 stops with an error instead |
| Other models | unloaded from the card before encoding, sampling and decoding | no setting |
| SSD | its speed is tested for 1.5 s once per session, 64 threads read. Reading starts before the text is encoded | no setting |
| Length | rounded up. Two more frames are made, and *MAGI-2 Home Decode* removes the last two, which nearly stand still. It cuts the sound to match | to keep them, connect `latent` to *VAE Decode* |
| Prompt | placed inside the fixed Chinese text of Sand.ai's code. `{a\|b}` picks one at random, as elsewhere in ComfyUI | no setting for the fixed text |
| First picture | only the first of a batch, scaled and cropped around its centre | crop it before |
| Noise | made from `seed` by our sampler, or by ComfyUI in *KSampler*: the same seed gives another clip | choose the sampler |
| Self-test | up to 30 s before the first clip, and after a new driver, card, PyTorch or version of these nodes | no setting. Result: `magi2_home_selftest.json` in ComfyUI's `user` folder |

## Limits

- Tested on two machines, with an RTX 5090 and an RTX PRO 4500. The largest clip was 5 seconds at 896×512.
- A body that spins fast came out wrong in half of 12 test clips, made with 4-bit weights at 1280×720.
- A first picture is experimental: in our only test the contrast grew harsher than in the picture, and part of the floor broke up.
- Writing can be misspelled: a board came out as "COFFEEE".
- A latent as input works only through *KSampler*, with denoise below 1. We have not tested it.
- Not yet: last frame, reference pictures, videos and sounds, LoRA, samplers other than euler, several clips at once, Windows, RTX 40. MAGI-2-ComfyUI has references, LoRA and Windows today. Its *Decode* cannot read our `samples` yet, nor ours its.

## More

- [What worked and what failed](RESULTS.md): two days of tests, with numbers
- [The weights](https://huggingface.co/Mamad8/MAGI-2-experts-1-2-4-bit)

## Licence

Non-commercial use only. Neither MAGI-2 nor its output may be used to train other AI models. The Acceptable Use Policy (Annex 1 of the licence) applies. Full terms: [LICENSE](LICENSE), [NOTICE](NOTICE). The nodes are under the same licence, except the parts listed in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).

Unofficial modification based on the MAGI model by Sand.ai, not made or endorsed by Sand.ai. Copyright © 2026 SANDAI PTE. LIMITED. All rights reserved.
