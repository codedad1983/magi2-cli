# Without a card of your own

Rent one for an evening. You need an RTX 30, 40 or 50, a workstation card of these generations or an A100, and 170 GB of free disk. H100 and T4 don't work: the nodes have no kernels for them.

## Google Colab

Experimental. A notebook with three cells installs everything and opens ComfyUI: [On Google Colab](google-colab.md). On an A100, 5 seconds at 896×512 take 3 min 54 s, the first clip 8 min 13 s.

## A rented machine

On RunPod, vast.ai or another provider, take a template with PyTorch, 170 GB of disk (350 GB for our own file), a local NVMe SSD and driver 580 or newer. In its terminal, in the folder with the space (`df -h` shows it):

```bash
curl -fsSLO https://raw.githubusercontent.com/mamad8c/ComfyUI-MAGI2-Mamad/main/installer.py && python3 installer.py --new --start
```

It shows card, RAM and disk, then installs ComfyUI, PyTorch and the nodes, downloads the weights and starts ComfyUI. The same line goes on after a stop, and starts ComfyUI again after a restart.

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
