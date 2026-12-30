# Your PC

The nodes adapt to your card, RAM and SSD: change nothing for your first clip. [Time Estimate](workflows/time-estimate.md) calculates the time for your PC.

## Your card

5 seconds of video, from Run to the finished MP4:

| Card memory | Card | RAM | 640×368, 8 steps | 896×512, 16 steps | 1280×720, 16 steps |
|---|---|---|---|---|---|
| 8 GB | RTX 5090 ¹ | 32 GB | 1 min 54 s | — | — |
| 12 GB | RTX 5090 ¹ | 32 GB | 1 min 46 s | — | — |
| 16 GB | RTX 5090 ¹ | 32 GB | 1 min 43 s | — | — |
| 20 GB | RTX 4000 Ada | 71 GB | — | 9 min 26 s | 23 min 3 s |
| 24 GB | RTX PRO 4000 | 24 GB | — | 5 min 54 s | 16 min 6 s |
| 24 GB | RTX 4090 | 61 GB | — | 3 min 45 s | 7 min 43 s |
| 32 GB | RTX 5090 | 60 GB | — | 2 min 4 s | — |
| 48 GB | A40 | 50 GB | — | 8 min 11 s | — |

¹ Limited to this memory. A slower card takes longer.

All with an SSD at 6.4 GB/s or more. With [8 steps](workflows/lora-8-steps.md), 896×512 took 1 min 24 s instead of 2 min 4 s on the RTX 5090. [All times](results.md#clips)

### What to take

| Card memory | Workflow | Up to, with 32 GB of RAM ² |
|---|---|---|
| 8 GB | [8 steps](workflows/lora-8-steps.md), set to 640×368 | 5 seconds |
| 12 GB | [The main workflow](workflows/main.md), or [1280×720](workflows/720p.md) | 44 seconds at 896×512, 21 at 1280×720 |
| 16 GB | the same | 60 seconds at 896×512, 32 at 1280×720 |
| 24 GB | the same | 60 seconds at 896×512, 44 at 1280×720 |
| 32 GB | the same | 60 seconds at 896×512, 54 at 1280×720 |

² At 12.5 frames per second. From 12 GB on by calculation, for longer clips see the time first. [More RAM and sizes](#the-longest-clip)

Which weights you take depends on your SSD, not on your card: *Download* proposes the best that fit. [*Choose Quality*](workflows/text-to-video.md#fast-good-or-best) shows how long your clip takes with Fast, Good and Best.

- **8 GB:** close other programs that use the card before you press Run.
- **Up to 20 GB:** keep `trunk_layers` in *Load Model* at -1. Layers that do not fit on the card then wait in RAM.
- **48 GB and more:** *Load Model* moves ComfyUI's other models off the card before each clip. If they fit beside MAGI-2, switch off `unload_models`, and they need not load again.

## Less than 32 GB of RAM

24 GB are enough, also at 1280×720. 16 GB were enough for 5 seconds at 640×368. Layers that do not fit in RAM are read from the SSD in every step.

- Close large programs, such as the browser. You can open ComfyUI's page on another device.
- If a message about free RAM names a number, enter it as `ram_gb` in *Load Model*.

## A slow SSD

Every step reads 80 to 90 GB of experts with 32 GB of RAM, so on a fast card the SSD sets the pace. The same RTX 5090, limited to 24 GB, took 2 min 11 s with an SSD at 11.4 GB/s and 6 min 56 s at 3.5 GB/s.

What helps, best first:

1. Look in the BIOS whether the slot of your NVMe SSD runs at x4. It costs nothing, and raised 1.7 GB/s to 3.3 on one PC with an RTX 5090.
2. Move `magi2_1-2-4bit.safetensors` to your fastest SSD and leave a link in `models/diffusion_models`.
3. Make [several clips in one run](workflows/several-clips.md). They share the reading: four took 2 min 11 s each at 3.5 GB/s.
4. Add RAM. It holds experts, so fewer are read.

**If the GB/s in the log fall during a clip,** the SSD is too hot. A heat sink helps. So does a copy of the weights on a second SSD: the nodes then read from both. Switch it on once, with ComfyUI's Python in the folder of these nodes: `python engine/replicas.py FILE COPY`.

A smaller picture hardly helps, because the same experts are read.

## The longest clip

Calculated: seconds at 12.5 frames per second, if other programs use little of the card and the RAM. At 25 frames per second, expect about half.

| Card | RAM | 1280×720 | 896×512 | 640×368 |
|---|---|---|---|---|
| 8 GB | 16 GB or more | — | 2 | 4 ² |
| 12 GB | 16 GB | 6 | 12 | 25 |
| 12 GB | 32 GB or more | 21 | 44 | 60 ¹ |
| 16 GB | 16 GB | 11 | 24 | 47 |
| 16 GB | 32 GB | 32 | 60 ¹ | 60 ¹ |
| 16 GB | 64 GB | 42 | 60 ¹ | 60 ¹ |
| 24 GB | 16 GB | 22 | 46 | 60 ¹ |
| 24 GB | 32 GB | 44 | 60 ¹ | 60 ¹ |
| 24 GB | 64 GB | 60 ¹ | 60 ¹ | 60 ¹ |
| 32 GB | 16 GB | 33 | 60 ¹ | 60 ¹ |
| 32 GB | 32 GB | 54 | 60 ¹ | 60 ¹ |
| 32 GB | 64 GB | 60 ¹ | 60 ¹ | 60 ¹ |

¹ Or more. ² 5 seconds [worked](#your-card) with 32 GB of RAM.

**A clip that fits can still take more than an hour.** 16 steps of 30 seconds at 1280×720 take about 83 minutes on an RTX 5090, by calculation. [The workflow for 30 seconds](workflows/30-seconds.md) took 10 min 39 s.

## How the nodes use your memory

Before each clip, the nodes choose the fastest way that fits:

- The whole clip at once, if the card has room for it. Otherwise in pieces, and between them the clip's data can wait in RAM.
- Trunk layers that do not fit on the card wait in RAM. Those that do not fit there either are read from the SSD in every step.

This takes time, but with full attention the steps give the same result, bit for bit. Only the decoding can differ a little: on a small or full card, *Decode* makes the pictures in overlapping parts.

If the card still fills up, the finished steps are kept and the current one is repeated with less on the card.

The [report](reference/report.md) says what was chosen. To choose yourself, use `piece_tokens`, `waiting_tokens` and `trunk_from_ssd` in [Load Model](reference/settings.md#magi-2-home-load-model).

## A rented machine or a container

[From an empty machine to the open page](without-a-card.md): one command. `python3 installer.py --check` measures card, driver, RAM and drive in 30 seconds and installs nothing.

Check these before you download 318 GB:

- **SSD:** ask for a local NVMe SSD.
- **RAM:** the limit of the container counts, not the RAM of the machine. The nodes stay below it.
- **Driver:** 580 or newer. You cannot change it from inside a container.
- **Processors:** if you may use fewer than the report shows under "Threads", set `OMP_NUM_THREADS` to that number before you start ComfyUI.

This tests card, driver and PyTorch in about two minutes, without the model files. In the ComfyUI folder:

```bash
python custom_nodes/ComfyUI-MAGI2-Mamad/tests/card_check.py
```

## Windows

This check shows in about 10 minutes, without the model files, whether the nodes run on your PC. In PowerShell, in the folder that holds `python_embeded` and `ComfyUI`:

```powershell
.\python_embeded\python.exe -s .\ComfyUI\custom_nodes\ComfyUI-MAGI2-Mamad\tests\windows_check.py
```

It writes `magi2_windows_check.txt`. If something fails, [open an issue](https://github.com/mamad8c/ComfyUI-MAGI2-Mamad/issues) and attach the file.
