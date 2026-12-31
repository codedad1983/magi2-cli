# On Google Colab

Experimental. You need a paid plan or compute units, for a card with enough memory.

1. [Open the notebook](https://colab.research.google.com/github/mamad8c/ComfyUI-MAGI2-Mamad/blob/main/notebooks/magi2_colab.ipynb) (`notebooks/magi2_colab.ipynb`).
2. Choose the card under *Runtime* > *Change runtime type*.
3. Run the three cells one after the other. The last one opens ComfyUI.
4. In ComfyUI: *Templates* > *ComfyUI-MAGI2-Mamad* > the first picture. Press **Only shot 1** in *Empty Latent* for 8 of the 30 seconds, then **Run**.

## Which card

5 seconds at 896×512, 8 steps with the LoRA:

| Card | First clip | Every next one | Weights |
|---|---|---|---|
| A100 (40 GB) | 8 min 13 s | 3 min 54 s | 75% of the experts, 88 GB |
| G4 (RTX PRO 6000, 96 GB) | 10 min ¹ | 2 min ¹ | all, 113 GB |
| L4 (24 GB) | 25 min ¹ | 20 min ¹ | 75% of the experts, 88 GB |

¹ Calculated, for a drive that reads 0.28 GB/s, as on the machine with the A100.

These nodes don't run on a T4 or a TPU.

## Why 75% of the experts

Colab's drive is slow. What fits neither in RAM nor on the card is read again in every step. On an A100, 75% of the experts fit: the first step takes 4 min 35 s, every other one 17 s. With all of them, about 100 seconds of waiting would come on top of every step, by calculation.

The notebook chooses this by itself. The clip comes out differently than with all experts, and [details may suffer](workflows/fewer-experts.md). In stories with several shots, cuts can blur, and clips that go on from another one (*Continue Clip*, *Scenes*) can get light dots. For all of them, choose *mix* in the second cell.

**Did you download all of them already?** Set `experts` in *Load Model* > *More settings* to 75%.

## Good to know

- **The first clip takes longest.** Colab reads the weights once. Make your next clips in the same session, without restarting ComfyUI.
- **Room on the drive:** 108 GB with everything else for 75% of the experts, 134 GB for all. Our own file (338 GB) does not fit.
- **When the session ends, the drive is empty again.** Tick *clips_on_google_drive* in the third cell, and your clips go to the folder `MAGI-2` in your Google Drive.
- **Leave the third cell running,** or Colab ends the session sooner.
- **Do other programs need RAM?** Set `max_ram_gb` in *Load Model* > *More settings*, for example to 75. If Colab runs out of RAM, the session ends.
