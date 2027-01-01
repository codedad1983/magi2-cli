"""Compare streaming attention with a local baseline on a single CUDA GPU.

git show 185fb57:backend/attention.py > /tmp/attention_baseline.py
python tests/bench_consumer_attention.py /tmp/attention_baseline.py

Only generated inputs are used. Query resets and output checks are untimed.
"""

import argparse
import importlib.util
import json
from pathlib import Path
from statistics import median

import torch


def load(path):
    spec = importlib.util.spec_from_file_location("attention", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.attention_with_sinks


@torch.inference_mode()
def measure(rows, before, after, repeats):
    torch.manual_seed(8391)
    q = torch.randn(rows, 64, 128, device="cuda", dtype=torch.bfloat16)
    k, v = (torch.randn(rows, 8, 128, device="cuda", dtype=q.dtype) for _ in range(2))
    sinks = torch.linspace(-5, 15, 64, device="cuda")
    scratch = torch.empty_like(q)
    baseline = before(q, k, v, sinks, rows)
    scratch.copy_(q)
    actual = after(scratch, k, v, sinks, rows, reuse_query=True)
    assert actual is scratch
    identical = torch.equal(baseline, actual)
    if not identical:
        for ref, out in zip(baseline.split(256), actual.split(256)):
            torch.testing.assert_close(out, ref, rtol=0.016, atol=0.016)
    del baseline, actual
    torch.cuda.synchronize()
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    methods = [("baseline", before, {}), ("reuse", after, {"reuse_query": True})]
    samples = {name: [] for name, *_ in methods}
    for i in range(repeats):
        for name, fn, kwargs in methods[:: (-1 if i % 2 else 1)]:
            scratch.copy_(q)
            torch.cuda.reset_peak_memory_stats()
            used = torch.cuda.memory_allocated()
            start.record()
            result = fn(scratch, k, v, sinks, rows, **kwargs)
            stop.record()
            stop.synchronize()
            extra = torch.cuda.max_memory_allocated() - used
            samples[name].append((round(start.elapsed_time(stop), 3), extra))
            del result
    result = {"tokens": rows, "bitwise_equal": identical}
    for name, pairs in samples.items():
        timings, peaks = zip(*pairs)
        result[name] = dict(ms=timings, median_ms=median(timings), peak_extra_bytes=max(peaks))
    return result


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("baseline", type=Path)
    args.add_argument("--tokens", nargs="+", type=int, default=[8192, 27391])
    args.add_argument("--repeats", type=int, default=5)
    args.add_argument("--cap-gib", type=float)
    config = args.parse_args()
    if config.cap_gib:
        torch.cuda.set_per_process_memory_fraction(config.cap_gib * 1024**3 / torch.cuda.mem_get_info()[1])
    before = load(config.baseline)
    after = load(Path(__file__).resolve().parents[1] / "backend" / "attention.py")
    print(
        json.dumps(
            dict(
                gpu=torch.cuda.get_device_name(),
                torch=torch.__version__,
                cuda=torch.version.cuda,
                dtype="bfloat16",
                heads=64,
                kv_heads=8,
                head_dim=128,
                cap_gib=config.cap_gib,
                samples=[measure(n, before, after, config.repeats) for n in config.tokens],
            ),
            indent=2,
        )
    )
