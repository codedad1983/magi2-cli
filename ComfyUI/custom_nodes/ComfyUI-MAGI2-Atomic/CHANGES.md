# Changes from MAGI-2-ComfyUI

Independent work by Atomic Chat, based on [alisson-anjos/MAGI-2-ComfyUI at 7ffebb5](https://github.com/alisson-anjos/MAGI-2-ComfyUI/tree/7ffebb578eb8de1669a228dcb903f0e00fa1f81a) and [Sand AI MAGI-2](https://github.com/SandAI-org/MAGI-2). The comparison target was a different upstream revision. See the [benchmark](benchmarks/rtx-5090-q3/).

The fork changes node registration, model loading and batch execution. Atomic adds a C++/CUDA denoiser, INT8 expert operations, weight transfers, a separate encoder worker, API examples and tests. The original agreement and attribution accompany the snapshot in [LICENSE](LICENSE) and [NOTICE](NOTICE).

## Modified files

- `.gitignore`
- `README.md`
- `__init__.py`
- `backend/pipeline.py`
- `backend/w4a8_ops.py`
- `nodes.py`

## Files added by this distribution

- `benchmarks/previous-runs/README.md`
- `benchmarks/previous-runs/metrics.json`

- `CHANGES.md`
- `backend/cuda_rotation.py`
- `backend/fast_rotation.py`
- `backend/moe_binary.py`
- `backend/moe_blackwell.py`
- `backend/rotate256.cu`
- `backend/trace.py`
- `benchmarks/rtx-5090-q3/README.md`
- `benchmarks/rtx-5090-q3/alisson-equivalent-settings.json`
- `benchmarks/rtx-5090-q3/atomic-api.json`
- `benchmarks/rtx-5090-q3/metrics.json`
- `benchmarks/rtx-5090-q3/sfw_batch.txt`
- `benchmarks/rtx-5090-q3/steps.csv`
- `benchmarks/rtx-5090-q3/upstream-sources.json`
- `benchmarks/rtx-5090-q3/weights-sha256.txt`
- `build.sh`
- `docs/benchmark.jpg`
- `docs/logo.png`
- `encoder_worker.py`
- `examples/Q1_16step_native.json`
- `examples/Q1_16step_triton.json`
- `examples/Q2_16step_E8P_fused.json`
- `examples/Q2_E8P_6step_DMD2_native.json`
- `examples/Q2_E8P_6step_DMD2_triton.json`
- `examples/Q2_probe_E8P_fused.json`
- `examples/Q3_16step_INT8_MoE.json`
- `examples/Q3_16step_native.json`
- `examples/Q3_16step_triton.json`
- `examples/Q3_probe_2_of_16.json`
- `examples/Q3_probe_INT8_MoE.json`
- `examples/Q4_16step_INT8_MoE.json`
- `examples/Q4_16step_native.json`
- `examples/Q4_16step_triton.json`
- `examples/Q4_probe_INT8_MoE.json`
- `native/CMakeLists.txt`
- `native/adapter.hpp`
- `native/batched.cuh`
- `native/denoise.cpp`
- `native/experts.cu`
- `native/experts.hpp`
- `native/main.cu`
- `native/mma.cuh`
- `native/network.hpp`
- `native/projections.cuh`
- `native/storage.hpp`
- `native/transfers.hpp`
- `probe.sh`
- `runner.py`
- `tests/check_comfy.py`
- `tests/check_e8p_cuda.py`
- `tests/check_grouped.py`
- `tests/check_nodes.py`
- `tests/check_probe.py`
- `tests/check_q1_cuda.py`
- `tests/native_reference.py`
- `tests/test_denoiser.py`

Copyright © 2026 SANDAI PTE. LIMITED. All rights reserved.
