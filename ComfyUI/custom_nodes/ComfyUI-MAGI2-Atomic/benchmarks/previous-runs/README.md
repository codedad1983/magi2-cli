# Earlier RTX 5090 runs

Each row covers four different 640 × 352 videos at 12.5 fps with stereo audio. One batch per configuration. Only the first two rows form a matched pair.

| Run | Host RAM available | Steps | Sampler | Through four MP4s | Peak GPU |
|---|---:|---:|---:|---:|---:|
| W4A8, joint Triton experts | 241.3 GiB | 16 | 812.66 s | 835.67 s | 25.90 GiB |
| W3A8, joint Triton experts | 241.3 GiB | 16 | 737.37 s | 762.24 s | 22.44 GiB |
| QuIP# E8P, patched Triton | ~123 GiB | 6 with DMD2 | Unavailable separately | 474.71 s | 26.41 GiB |

In the first two runs we timed one shared text encode and counted it once per standalone total. Each total sums text encoding, sampling, decoding and export. Q3 saved 60.25 GB and 73.43 seconds per batch here. These timings predate the native CUDA sampler.

The E8P run used a separate host, a patched MAGI-2-ComfyUI node and a six-step DMD2 adapter. The time shown is the full client receipt. Embedded MP4 graphs identify the E8P checkpoint. That configuration is unsuitable for a direct speed ratio against either 16-step run.

Additional kernel checks covered a W4A8 INT8 head at 60,980 tokens without routing and E8P unpacking of 3,145,728 values from a real expert. All E8P values matched the reference in both CUDA and Triton.

[Selected measurements](metrics.json) · [Q3 sampler comparison](../rtx-5090-q3/) · [Setup](../../README.md)
