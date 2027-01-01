# EntroPack CUDA decode plans

EntroPack 0.1.10 stores the parsed layout and CUDA lookup tables on a tensor view. Rebuilding every view for every slab loses those tables. The streaming reader now keeps the validated compressed wrapper after a successful decode. It still copies the compressed data into the slot on each RAM or SSD hit and reconstructs the weights on every call.

The reader assumes immutable model files for the lifetime of a run. Reload the model after replacing weights. Each reader has its own entries indexed by slab name. A hit requires the same device, address, byte count, CUDA stream and configuration object. Two slabs can alternate on the same slot without sharing a lookup table. A move to another slot rebuilds that slab's entry. Growing a slot drops the old views so they cannot hold retired allocations. Clearing the VRAM cache and closing the reader both release the plans.

## Memory and controls

The default limit is 10,000 entries. The reader also bounds estimated table storage to 1/64 of device memory, up to 512 MiB, shared across dynamic tiers. These are additional allocations outside the compressed weight budget. The estimate counts plan tensors rounded to 512 bytes, with a 64 KiB estimate for unknown layouts. It excludes Python objects, allocator fragmentation and CUDA context memory. Emergency VRAM recovery disables reuse for the rest of the run.

Set `MAGI2_EP_PLAN_LIMIT=0` before starting ComfyUI for the uncached path. A positive integer changes the entry limit. The reader reports `decode_hits`, `decode_misses`, `decode_plans` and `decode_plan_bytes` in `stats()`. The first two count lookups while reuse is enabled. The last two describe the entries currently retained.

## Reproduce the layer comparison

Run from the repository root with PyTorch, Triton, CuPy and EntroPack installed. Start with one head. All 16 heads of layer 10 in PerExpert 3.4b require roughly 5 GiB of pinned host memory just for compressed weights.

```bash
python bench_entropack.py /path/to/entropack_perexpert_3.4b_sharded
python bench_entropack.py /path/to/entropack_perexpert_3.4b_sharded --heads 16 --tokens 30784
python bench_entropack.py /path/to/entropack_perexpert_3.4b_sharded --heads 16 --tokens 30784 --int8
```

The benchmark uses fixed synthetic inputs and top-8 routing, real weights, deterministic accumulation, and the same ping-pong transfer and grouped matrix multiplication paths as the sampler. It checks every result against the uncached output with zero tolerance. Each round measures off, on, on, off with synchronization at the boundaries. Both paths share a warmed GPU allocator. The first plan-building pass is reported separately. Use the extra allocated bytes field for retained memory. Peak memory during alternating runs includes the retained plans even when lookup is disabled.

Disk reads, attention, the text encoder and the VAE are outside the layer timer. When disk transfers dominate a render, even large reductions in layer compute may leave wall time unchanged.

## RTX 5090 measurements

PerExpert 3.4b, December 31, 2026. A layer comparison with the original decode function (PyTorch 2.9.1, CUDA 12.8, EntroPack 0.1.10) used layer 10, 16 heads, 256 slabs, synthetic top-8 routing and six samples per mode. The 5,341,858,272 input bytes were already in pinned RAM. All deterministic output checks matched exactly. Reuse retained about 9.65 MB of additional GPU allocations for this layer.

| Compute | Tokens | Original median | Warm median |
| --- | ---: | ---: | ---: |
| BF16 | 4,096 | 299.35 ms | 131.77 ms |
| BF16 | 30,784 | 516.17 ms | 319.40 ms |
| INT8 | 4,096 | 318.40 ms | 153.72 ms |
| INT8 | 30,784 | 449.14 ms | 262.15 ms |

A separate five-step sampler run used the prototype with a 10,000-entry limit, before the additional byte cap. It used the local ComfyUI environment (PyTorch 2.14.0+cu130), 640×352, 25 frames, 6,267 tokens, seed 42, Euler shifted, Mamad Attention, INT8, 42 GiB host cache and 16 GiB compressed VRAM cache. The first step took 206.9 s. The four subsequent step-boundary times were 86.16 s off, 80.96 s on, 81.25 s on and 81.61 s off. Step four reused all 9,520 plans. Both video and audio latents were finite. Peak PyTorch allocation reached 22.02 GiB. No VAE or MP4 encoding was timed.

Mean step time was 83.88 s off versus 81.10 s on (3.31% lower). These are different diffusion steps in one run with two observations per mode. Disk traffic was about 143 GiB per step, and timings vary. A separate direct-read sweep on one shard ranged from 1.59 to 1.66 GiB/s across seven thread and block-size combinations. Treat the full-run difference as indicative only.

A repeat with the final byte cap and the bundled benchmark at 30,784 tokens measured 448.51 → 313.91 ms in BF16 (30.0% lower) and 389.35 → 252.38 ms in INT8 (35.2% lower). All six measured outputs per mode matched their respective deterministic reference exactly. First cache-building passes took 506.28 ms and 388.93 ms, respectively. Timing differences between runs are why the table is a measurement of one setup, not an expected speedup for every device.

## Preparing Linux host pages

On Linux (including WSL), the EntroPack reader asks the existing exact-size pinned allocator to populate pages before CUDA host registration. The allocator uses MADV_POPULATE_WRITE on supported kernels. If the kernel rejects the advice, normal registration still follows. This only changes how host memory is prepared. It does not change model precision, slab placement, the disk format or how long weights remain in memory. Windows keeps its existing allocation path.

Set `MAGI2_EP_POPULATE=0` before launch to remove the EntroPack-specific request. For a control run turn off `keep_in_ram` too, since that setting already requests page preparation globally. The switch is independent of `MAGI2_EP_PLAN_LIMIT`.

To compare fresh host allocations with a sharded model, use Linux, CUDA and a filesystem supporting direct I/O. Each trial reads the expert weights for the selected heads and checks their SHA-256 digests outside the timer. The default is one head. Using 16 heads and two rounds reads about 43 GB in eight trials and needs about 5 GiB of pinned memory at a time.

```bash
python bench_entropack.py /path/to/entropack_perexpert_3.4b_sharded --loading --heads 16 --rounds 2
```

On the test system, layer 10 (256 slabs, 5,341,858,272 bytes) took a median 2.337 s without page preparation and 1.457 s with it. All bytes matched. Individual trials ranged from 1.405 to 2.579 s without and 1.220 to 2.943 s with preparation. Storage throughput varies, so measure on the target machine.

With the final plan cache enabled in both processes, the local ComfyUI environment ran the same two-step sampler twice (prepared pages first, control second). Both used the same saved text conditioning, seed 42, 640×352 at 12.5 fps for 2 seconds, Euler shifted, INT8, Mamad Attention, RAM 42 GiB and VRAM cache 16 GiB. The sampler logged 85.9 + 34.8 seconds for control and 72.6 + 34.3 seconds for prepared pages. Both peaked at 22.02 GiB of PyTorch allocations. All 295,680 video and 5,568 audio latent values were finite and exactly equal between runs. This single paired check excludes text encoding, VAE and MP4 writing. The two steps are a correctness and timing test, not a recommended sampling schedule.

## Optional INT8 (Compact E8)

Choose **Load Model → Advanced → entropack_compute → INT8 (Compact E8)** to try this path. BF16 (Exact) remains the default. INT8 (Fast) and the hardware advisor keep their previous behavior. The comparison target for Compact E8 is INT8 (Fast). INT8 still quantizes weights and activations, so it can differ from BF16.

The decoder writes each E8 coordinate in units of one half to a signed byte. The CPU checks both cosets and the extra parity bit before allowing this. A second kernel applies the original row scale, BF16 rounding, FP16 Hadamard products and whole-row INT8 quantization in registers. It reuses the byte buffer for the output. This avoids an intermediate BF16 weight matrix on eligible slabs. It does not change the checkpoint or reduce SSD traffic.

This experimental path uses the CUDA store template of EntroPack 0.1.10. The installed files are read without edits. It requires the recognized CUDA source and header, an NVIDIA GPU supported by INT8 (Fast), Triton, and a cached shared-table plan with 11 probability bits. Cold plans, unsupported shapes, wide alphabets and other formats use the usual INT8 conversion. Unsupported INT8 hardware uses BF16. The first compact result for each width is checked against regular INT8. A mismatch returns the reference result and disables the compact kernel for that reader.

Run the following command on a sharded model to compare both INT8 modes with warm plans, pinned weights and deterministic synthetic routing.

```bash
python bench_entropack.py /path/to/entropack_perexpert_3.4b_sharded --compact --heads 16 --tokens 30784
```

The benchmark verifies every output against INT8 (Fast) with zero tolerance. Peak allocations are listed in baseline and compact order. The first compact pass includes kernel initialization. Read the compact hit and fallback counters to confirm coverage. SSD bandwidth may dominate overall sampling even when this test shows a speedup.

On RTX 5090, PerExpert 3.4b layer 10 with 16 heads and 30,784 tokens measured 256.02 ms for INT8 (Fast) and 222.76 ms for Compact E8 (13.0% less time, six samples per mode). The first compact pass took 254.65 ms. Peak PyTorch allocation was the same. Across layer 10 from three checkpoints (PerExpert 3.4b and standard 2.3b and 3.4b), 506 of 512 slabs were eligible. Compact codes and scales matched regular INT8 exactly on all 506.

Before adding the automatic first-slab parity check, a two-step 640×352 sampler test on the same saved conditioning and seed as the page preparation test produced bit-identical video and audio latents. The second pass used Compact E8 for 8,444 of 9,216 expert slabs. It took 35.4 seconds compared with 34.3 seconds for the earlier INT8 (Fast) control. This disk-heavy run did not demonstrate a reliable sampling speedup. The isolated layer benchmark above includes the parity check.
