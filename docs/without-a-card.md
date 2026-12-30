# Without a card of your own

Rent one for an evening. You need an RTX 30, 40 or 50, or a workstation card of these generations, and 170 GB of free disk. A100, H100 and T4 don't work: the nodes have no kernels for them.

## Google Colab

Experimental. [Open the notebook](https://colab.research.google.com/github/mamad8c/ComfyUI-MAGI2-Mamad/blob/main/notebooks/magi2_colab.ipynb) (`notebooks/magi2_colab.ipynb`), choose the card under *Runtime* > *Change runtime type*, and run its three cells one after the other.

| Card | 5 seconds at 896×512, 8 steps |
|---|---|
| G4 (RTX PRO 6000, 96 GB) | 2 to 5 min ¹ |
| L4 (24 GB) | 6 to 25 min ¹ |

¹ Calculated, for a drive that reads 0.5 to 2 GB/s.

Both cards need a paid plan or compute units. Colab's drive has about 190 GB free: the 2-bit weights by Alissonerdx fit, our own file (338 GB with everything else) does not. When the session ends, the drive is empty again.

**Your clips:** tick *clips_on_google_drive* in the third cell. They then go to the folder `MAGI-2` in your Google Drive.

## A rented machine

On RunPod, vast.ai or another provider, take a template with PyTorch, 170 GB of disk (350 GB for our own file), a local NVMe SSD and driver 580 or newer. In its terminal, in the folder with the space (`df -h` shows it):

```bash
curl -fsSLO https://raw.githubusercontent.com/mamad8c/ComfyUI-MAGI2-Mamad/main/installer.py && python3 installer.py --new --start
```

It shows card, RAM and disk, then installs ComfyUI, PyTorch and the nodes, downloads the weights that fit and starts ComfyUI. The same line goes on after a stop, and starts ComfyUI again after a restart.

**Is the machine right?** `python3 installer.py --check` measures it in 30 seconds and installs nothing.

**Open ComfyUI**, from the terminal of your PC. Take the SSH command that your provider shows, and add `-L 8188:127.0.0.1:8188`:

```bash
ssh -L 8188:127.0.0.1:8188 root@ADDRESS -p PORT
```

As long as it is connected, ComfyUI is at `http://127.0.0.1:8188` in your browser.

Without SSH: add `--listen` to the first line and open port 8188 in the settings of the machine (RunPod: *Expose HTTP Ports*). The installer then prints the address. Whoever knows it can use your ComfyUI.

**Your clips:** in ComfyUI, right-click the video and save it. All of them are in `ComfyUI/output/video`:

```bash
scp -r -P PORT root@ADDRESS:PATH/ComfyUI/output/video .
```
