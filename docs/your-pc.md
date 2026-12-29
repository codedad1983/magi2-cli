# Your PC

Find your PC here. The nodes adapt to card, RAM and SSD by themselves; this page says when you should help. All times are in [Results](results.md#clips).

## A 24 GB card and 32 GB of RAM

Change nothing: the defaults are made for this PC. Close other programs that use the card.

An RTX 5090 limited to this memory took 2 min 11 s for 5 seconds at 896×512, and 5 min 15 s at 1280×720.

## 24 GB of RAM

It works, also at 1280×720. An RTX PRO 4000 took 5 min 54 s at 896×512.

- Close large programs on this PC, such as the browser. ComfyUI's page can also be opened from another device.
- If a message about free RAM names a number, enter it as `ram_gb` in *MAGI-2 Home Load Model*.

## A card with 20 GB

An RTX 4000 Ada took 9 min 26 s at 896×512 and 23 min 3 s at 1280×720.

- Keep `trunk_layers` in *Load Model* at -1. The layers that do not fit on the card then wait in RAM: 28 of 40, or 10.6 GB, at 896×512.
- If the [report](reference/report.md) shows no waiting for the SSD, a smaller `ram_gb` starts faster.

If a clip may not fit, the message says how many seconds should.

## A card with less than 20 GB

We tested none. Try it with a small, short clip, such as 3 seconds at 640×368, and [tell us what happens](https://github.com/mamad8c/ComfyUI-MAGI2-Mamad/issues). For people far from the camera, use 896×512.

## A card with 48 to 96 GB

Change nothing. All layers outside the experts stay on the card, and experts fill the rest. An A40 with 48 GB took 8 min 11 s.

`unload_models` in *Load Model* moves ComfyUI's other models off the card before each clip. Switch it off if they fit beside MAGI-2 and you want to skip loading them again.

## A slow SSD

Every step reads experts from the SSD: about 80 to 90 GB with 32 GB of RAM. On a fast card, the SSD therefore sets the pace. The same RTX 5090 with 24 GB of card memory and 32 GB of RAM took

- 2 min 11 s with 11.4 GB/s
- 6 min 56 s with 3.5 GB/s

What helps, best first:

1. Move `magi2_1-2-4bit.safetensors` to your fastest SSD and leave a link in `models/diffusion_models`.
2. Make [several clips in one run](workflows/several-clips.md). They share the reading: four on this PC took 2 min 11 s per clip.
3. Use more RAM. It holds experts, so fewer are read.

A smaller picture hardly helps, because the same experts are read. [Time estimate](workflows/time-estimate.md) shows what each change saves on your PC. With a hard disk or a network drive, try it and [tell us what happens](https://github.com/mamad8c/ComfyUI-MAGI2-Mamad/issues).

## Without a C compiler

Nothing to do. The programs for the card come ready-made for RTX 30, 40 and 50.

## A rented machine or a container

Check these before you download 318 GB:

- **SSD:** ask for a local NVMe SSD. The nodes measure its speed before the first clip and show it.
- **RAM:** the limit of the container counts, not the RAM of the machine. The nodes read this limit and stay below it.
- **Driver:** 580 or newer. You cannot change it from inside a container.
- **Processors:** the nodes also read this limit. If you may use fewer than the report shows under "Threads", set `OMP_NUM_THREADS` to that number before you start ComfyUI.

To test card, driver and PyTorch without the model files, run this in the ComfyUI folder. It takes about two minutes:

```bash
python custom_nodes/ComfyUI-MAGI2-Mamad/tests/card_check.py
```

## Windows

We tested on Linux. On Windows, try it, and tell us what happens. This check shows in about 10 minutes, without model files, whether the nodes run on your PC. In PowerShell, in the folder that holds `python_embeded` and `ComfyUI`:

```powershell
.\python_embeded\python.exe -s .\ComfyUI\custom_nodes\ComfyUI-MAGI2-Mamad\tests\windows_check.py
```

It writes `magi2_windows_check.txt`.

## Tell us

Did it work, or not? [Open an issue](https://github.com/mamad8c/ComfyUI-MAGI2-Mamad/issues) with your card, RAM, SSD, the message and the [report](reference/report.md).
