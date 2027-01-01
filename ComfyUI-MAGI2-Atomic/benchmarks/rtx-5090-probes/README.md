# RTX 5090 · Q3 development measurements

Four prompts, 60,980 total tokens, seeds 42–45, 640 × 352, no LoRA. Each probe ran only the first two steps of the original 16-step schedule. [All nine early builds and timings](early-steps.csv).

| Build | First step | Step 2 | Max relative L2 after step 2 |
|---|---:|---:|---:|
| Internal grouped Triton | 57.97 s | 43.78 s | Reference |
| First native implementation | 91.07 s | 50.36 s | — |
| BF16 MMA, overlapping attention and reads | 38.85 s | 33.49 s | 0.089% |
| Same with fast RMS | 37.72 s | 32.37 s | 0.129% |

The early CUDA implementation was slower than our own Triton control. Changes to tiling, weight prefetch and cache placement improved step 2. The final early variant took 26.0% less time on that step. Cache budgets varied across these experiments. L2 is the maximum over eight audio and video latent tensors relative to the internal control.

These probes preceded the released INT8 path. Use the [full four-clip comparison](../rtx-5090-q3/) for end-to-end results against the unmodified upstream engine. [Two-step example](../../examples/Q3_probe_2_of_16.json) · [All benchmarks](../)

## Released native CUDA path

The later [40-layer probe](q3-final.json) used the same three binary checksums as the [published release](../rtx-5070-q3/engine-sha256.txt). Its second step took **22.49 s**. Routed experts and dispatch took 8.88 s including waits, followed by 6.40 s for attention with sinks. Inside the routed interval, expert kernels took 7.82 s and the GPU waited 0.28 s for weights. The maximum relative L2 over eight latent tensors was 0.098% against the two-step internal Triton reference.

| Scope | Results | Reading the data |
|---|---|---|
| Two denoise steps | [29 measurements](probes.csv) · [Flags and binary hashes](configurations.json) | Group by layer count first. A 4-, 12- or 24-layer prefix measures a truncated network. L2 values use each row’s reference build. |
| One expert head | [13 measurements](kernels.csv) | Layer 2, head 0, 60,980 input tokens. Each trial averaged 24 CUDA graph replays. Routing and weight delivery are outside the timer. |

The expert-head probes measure Q2 E8P, Q3 and Q4 kernel variants. They do not predict how long a video takes. For latency and cost use [complete graphs](../rtx-5090-single/).
