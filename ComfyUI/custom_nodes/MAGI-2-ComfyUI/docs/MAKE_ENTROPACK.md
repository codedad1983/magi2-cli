# Make your own EntroPack version

Choose the number of bits, and get a version of MAGI-2 that works in our nodes. Two kinds:

| | What it does |
|---|---|
| **Per-Expert** (`perexpert`) | The experts that matter more for the picture, the sound and the text get more bits. Better at the same size |
| **Uniform** (`uniform`) | Every expert gets the same bits |

> **Experimental.** The plan of bits and the file format are covered by tests, but we have not yet made a whole version with this tool and compared it with our published ones. Test one part first, and compare it with `measure.py`.
>
> **Per-Expert needs a measurement of the experts.** Ours is not ready yet and will come with a later version. Until then, make your own first ([Which experts matter](#which-experts-matter)) and give it with `--importance`, or use `--mode uniform`, which needs none.

Our ready versions are in [Your PC](YOUR_PC.md). Make your own only when you want another size.

## What you need

- An **NVIDIA** card. Packing runs on CUDA; AMD cards cannot do it.
- The custom node from GitHub in `ComfyUI/custom_nodes`, and EntroPack: `python install_entropack.py`
- **Disk:** the size of your version and about 30 GB more.
- **Internet:** the original model is about 900 GB. The tool downloads one of its 41 parts, packs it, deletes it and takes the next.
- **Time:** mostly the download. 900 GB take about 2 hours at 1 Gbit/s and 20 hours at 100 Mbit/s.

Nothing is uploaded. The files stay on your disk.

## Which number of bits

About how large the result is, without the text encoder and decoders:

| Bits | 1.8 | 2.2 | 2.5 | 3 | 3.4 | 5 | 8 |
|---|---|---|---|---|---|---|---|
| Size | 125 GB | 148 GB | 165 GB | 194 GB | 217 GB | 310 GB | 484 GB |

- **1.8 is the lowest we recommend.** Our Per-Expert version with 1 bit gave no picture at all in our test, only colored spots.
- Per-Expert goes up to 5 bits on average. Above that, use `uniform`, up to 8.

## Make it

Run these in the folder of the custom node, with the Python of your ComfyUI.

**1. See the size and the plan.** Downloads and makes nothing:

```bash
python tools/entropack/make.py --mode uniform --bits 2.5 --output /models/entropack_2.5b_sharded --plan-only
```

**2. Test one part** (about 25 GB of download), to see that your PC can do it:

```bash
python tools/entropack/make.py --mode uniform --bits 2.5 --output /models/entropack_test --parts 12
```

**3. Make the whole version:**

```bash
python tools/entropack/make.py --mode uniform --bits 2.5 --output /models/entropack_2.5b_sharded
```

For Per-Expert, use `--importance mine.safetensors` in place of `--mode uniform`. You can stop at any time: the same command continues with the part where it stopped.

**4. Use it.** Put the folder in `ComfyUI/models/diffusion_models`, press **R** and choose it in **MAGI-2 · Load Model**. The name of the folder must start with `entropack`.

| Option | What it does |
|---|---|
| `--source FOLDER` | You already have the original `sand-ai/MAGI-2`. Nothing is downloaded, and your files are never deleted |
| `--keep-original` | Keep the downloaded parts |
| `--min-bits`, `--max-bits` | Per-Expert: the limits for a single expert. Automatic and 5 |
| `--shared-bits` | Bits for everything that is not a routed expert. 8; it is a small part of the model |
| `--importance FILE` | Per-Expert: the measurement of the experts, see below. Needed for now |

## Measure it

Compares your version with the original, on layers 2, 10, 20 and 36. Each layer needs one part of the original, about 25 GB:

```bash
python tools/entropack/measure.py /models/entropack_2.5b_sharded --json result.json
```

You can give several folders, to compare them, and fewer layers with `--layers 10`.

| Column | Meaning |
|---|---|
| `bits` | Real bits for every weight of the experts |
| `video`, `sound`, `text` | Error in the result of the experts. 0 is identical to the original. Lower is better |
| `worst` | The expert with the largest error |
| `unpack` | Time that your card needs to unpack the layer |

The numbers are good to compare versions. They do not replace your eyes: always make a video with the same prompt and seed too.

## Which experts matter

`importance.py` finds how much each of the 147,456 experts matters. While the model makes videos (1280×720, 5 seconds and 16 steps by default), it calculates how much the result would change if the weights of an expert were a little wrong.

It has six prompts of its own, with speech, music, action, nature and animation. They take more than 2 hours on an RTX 5090. If you make mostly one kind of video, give your own prompts, one per line; without `--prompts` it uses ours:

```bash
python tools/entropack/importance.py --model /models/entropack_perexpert_3.4b_sharded --prompts my_prompts.txt --output mine.safetensors
python tools/entropack/make.py --bits 2.5 --importance mine.safetensors --output /models/entropack_perexpert_mine_sharded
```

Use different subjects and sounds: an expert that none of your prompts needs gets the fewest bits. Measure with the largest version that you have; the packing itself always starts from the original weights.
