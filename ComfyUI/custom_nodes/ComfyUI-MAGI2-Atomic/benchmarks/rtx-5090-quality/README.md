# MAGI-2 482B · how much changed between Q2, Q3 and Q4?

**Q3 saved 60.25 GB and 68.57 seconds through MP4 versus Q4 on this prompt.** Their mean technical image scores were 0.24 points apart at the original 640 × 352 and 2.07 points apart after resizing. Q2 saved another 77.46 GB over Q3, but only 5.82 seconds. Q2 had the highest consistency scores and the least motion.

[**Download the interactive comparison**](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.1.0/MAGI-2-RTX-5090-quality.html) · [Watch the MP4](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.1.0/MAGI-2-RTX-5090-Q2-Q3-Q4.mp4) · [Summary CSV](summary.csv) · [195 frames CSV](frames.csv) · [Raw scores](measured.json) · [Generation protocol](../rtx-5090-single/)

Open the downloaded HTML in a browser. It contains the original videos, all three soundtracks and nine charts. Click a line to inspect that moment in every video.

## One prompt, three outputs

We scored the original MP4s from one RTX 5090. Each used the same Labrador prompt, seed 45, Qwen embeddings, initial video and audio noise, 16 Euler steps and no LoRA. Q2 uses QuIP# E8P and BF16 MMA. Q3 and Q4 use INT8 MoE. This comparison includes differences in both weights and execution paths.

| Measure | Q2 · E8P | Q3 · W3A8 | Q4 · W4A8 |
|---|---:|---:|---:|
| Time through MP4 | 163.16 s | 168.98 s | 237.54 s |
| MUSIQ · original 640 × 352, /100 | 56.41 | 63.36 | 63.60 |
| MUSIQ · 512 × 281, /100 | 53.90 | 59.51 | 61.58 |
| Aesthetic prediction · /10 | 6.94 | 6.93 | 7.07 |
| Subject consistency · DINO | 0.9249 | 0.8874 | 0.9180 |
| Scene consistency · CLIP | 0.9837 | 0.9575 | 0.9730 |
| Visual prompt · CLIP B/32 cosine | 0.3853 | 0.3897 | 0.3893 |
| Visual prompt · CLIP L/14 cosine | 0.2882 | 0.2937 | 0.3007 |
| Motion · mean p90 flow, px/pair | 13.10 | 13.77 | 16.24 |
| Warp residual · luma MAE, /255 | 1.96 | 2.21 | 2.22 |

**How to read this.** Q4 has the highest mean MUSIQ at both scales. At native size, Q4 scores higher than Q3 on 36 of 65 frames. Q3 scores higher than Q2 on 58. The two CLIP encoders disagree on whether Q3 or Q4 better matches the visual sentence. Movement and framing affect consistency. A dog that stays still can score well on consistency while failing the requested action.

We evaluated one prompt and one seed per checkpoint. The 65 adjacent frames share content and motion. They cannot establish statistical significance across prompts, equivalence to BF16 or a general quality ranking. No overall score is assigned.

## When does the gap open?

[![MUSIQ for each of the 65 frames at two input sizes. Q3 and Q4 are closest at native size.](quality.svg)](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.1.0/MAGI-2-RTX-5090-quality.html)

| Mean MUSIQ at 512 px | Q2 | Q3 | Q4 | Q4 minus Q3 |
|---|---:|---:|---:|---:|
| Frames 1–22 | 50.87 | 54.34 | 53.92 | −0.42 |
| Frames 23–44 | 54.30 | 59.96 | 62.11 | +2.15 |
| Frames 45–65 | 56.64 | 64.45 | 69.05 | +4.60 |

At 512 px, the largest lead for Q3 over Q4 is at **frame 4** (0.24 s, +15.65). The largest lead for Q4 is at **frame 27** (2.08 s, +12.37). On average Q4 pulls ahead in the final third. These are matched timestamps, and the dog is in a different pose in each video.

## What the metrics measure

Four dimensions follow [VBench's metric definitions](https://github.com/Vchitect/VBench/tree/fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490/vbench) on this custom prompt. We decoded with PyAV, ran batched FP32 inference on Apple MPS and used a timm implementation of DINO with the original weights and positional interpolation. These adaptations can change scores slightly. This is a local subset of the protocol and has no official VBench leaderboard score.

- **Technical image quality.** [MUSIQ-SPAQ](https://github.com/chaofengc/IQA-PyTorch) predicts a score on each decoded frame without a reference. We used VBench's `longer` mode, resizing float RGB to 512 × 281 without antialiasing. We also ran native 640 × 352 to measure sensitivity to that choice. Each mean covers all 65 frames. The score is expressed in points. There is no BF16 reference in this test.
- **Aesthetics.** The [LAION linear predictor](https://github.com/LAION-AI/aesthetic-predictor) uses normalized CLIP ViT-L/14 features. We report the raw score averaged over all frames. It reflects learned preferences.
- **Consistency.** For each frame after the first, average two cosine similarities, one to frame 1 and one to the preceding frame. Clamp each cosine at zero first. Average over 64 pairs. [DINO ViT-B/16](https://github.com/facebookresearch/dino) uses the frame resized to a 224 px short edge. [CLIP ViT-B/32](https://github.com/openai/CLIP) uses a 224 px center crop. Neither isolates the dog or the background with a mask.

### Additional checks

- **Prompt match.** We compare frame embeddings to the first visual sentence with two CLIP encoders and average over frames. The [JSON](measured.json) also includes the full prompt with camera and sound instructions. Frame similarities cannot tell whether the actions happen in order or if the audio fits.
- **Motion.** OpenCV DIS estimates backward flow. We average the 90th percentile of pixel displacement across 64 pairs. Warp residual is the mean absolute luma error over valid pixels after warping the previous frame. Occlusion, motion blur and camera movement influence it. Laplacian variance in the CSV is sensitive to texture and noise.
- **Sound.** The first 229,320 samples per channel after AAC decoding span 5.2 seconds. Q2, Q3 and Q4 measure −39.69, −39.81 and −39.93 dBFS RMS with zero clipped samples. Left/right correlation exceeds 0.998 for each. These are level and channel checks. Listen to the separate tracks to judge timing and naturalness.

## Reproduce

From the repository root, `python3 benchmarks/verify.py` checks the source hashes, series lengths, means and both CSVs offline without model weights. [Source MP4s and API graphs](../rtx-5090-single/) are in the adjacent folder.

To recompute the scores, use a separate Python 3.12 environment. [Requirements](requirements.txt) records the macOS arm64 environment. [The evaluator](quality_eval.py) downloads five public model files, verifies their SHA-256 digests and keeps them in the local cache. No generation model is required. The initial evaluation used `--device mps` with OpenCV 5.1.0. Other devices, decoders or OpenCV builds can produce slightly different values.

```sh
cd benchmarks/rtx-5090-quality
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python quality_eval.py --device cpu --output evaluation.json
.venv/bin/python export_scores.py evaluation.json --out recomputed
```

The CSV uses one-based frame numbers. Time is the start of each frame in seconds. Metrics comparing adjacent frames are blank on frame 1. [Rebuild the plot and tables](export_scores.py) with `python3 export_scores.py measured.json --out rebuilt` using the standard library.
