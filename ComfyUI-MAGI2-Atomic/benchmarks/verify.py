"""Verify the bundled RTX 5090 measurement files locally. Python 3.9+, no model required."""
from pathlib import Path
import csv
import hashlib
import json
import math
import statistics

ROOT = Path(__file__).resolve().parent
PAIR = ROOT / "rtx-5090-q3"
SINGLE = ROOT / "rtx-5090-single"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def table(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def require(condition, label):
    if not condition:
        raise ValueError(f"Inconsistent benchmark data: {label}")


def same(a, b, label):
    require(math.isclose(float(a), float(b), abs_tol=0.000001), label)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_files(folder):
    for line in (folder / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        checksum, name = line.split("  ", 1)
        path = (folder / name).resolve()
        require(folder in path.parents and digest(path) == checksum, name)


def peaks(path):
    rows = table(path)
    gpu = max(float(r["gpu_mib"]) for r in rows) / 1024
    rss = max(int(r["denoiser_rss"]) + int(r["python_rss"]) for r in rows) / 2**30
    return gpu, rss


def steps(report):
    result = [e for e in report["events"] if e["event"] == "step"]
    require([e["step"] for e in result] == list(range(1, 17)), "step sequence")
    require(report["probe_steps"] == 0 and report["lora"] == "Off", "schedule")
    return result


def compare_engines():
    meta = read(PAIR / "metrics.json")
    inputs = read(PAIR / "input-checks.json")
    require(inputs["atomic_text_sha256"] == inputs["upstream_text_sha256"], "embeddings")
    require(len(inputs["atomic_noise_sha256"]) == 8 and
            sorted(inputs["atomic_noise_sha256"]) == sorted(inputs["upstream_regenerated_noise_sha256"]),
            "eight initial noise tensors")
    atomic, stock = meta["atomic"], meta["alisson"]
    ratio = stock["sampler_s"] / atomic["sampler_s"]
    same(ratio, meta["speedups"]["sampler_s"], "sampler ratio")
    for run, label, total, overhead in (
        (atomic, "atomic", "workflow_s", "remaining_s"),
        (stock, "upstream", "stage_sum_s", "save_s"),
    ):
        same(sum(run[k] for k in ("encode_s", "sampler_s", "decode_s", overhead)), run[total], label)
        gpu, rss = peaks(PAIR / f"{label}-telemetry.csv")
        same(gpu, run["resources"]["gpu_gib"], "peak GPU")
        same(rss, run["resources"]["process_rss_gib"], "peak RSS")
    recorded = table(PAIR / "steps.csv")
    events = steps(read(PAIR / "atomic-sampler.json"))
    require(len(recorded) == 16, "paired CSV length")
    for row, event in zip(recorded, events):
        same(row["atomic_s"], event["seconds"], "step duration")
        same(row["step"], event["step"], "step number")
    same(sum(float(r["stock_s_rounded_by_upstream"]) for r in recorded), stock["sum_steps"], "upstream steps")
    same(sum(e["seconds"] for e in events), atomic["sum_steps"], "Atomic steps")
    print(f"Q3, four clips: sampler {ratio:.4f}x, upstream stage sum {stock['stage_sum_s']:.2f} s, "
          f"Atomic graph {atomic['workflow_s']:.2f} s")


def compare_checkpoints():
    verify_files(SINGLE)
    verify_files(ROOT / "rtx-5090-probes")
    reference = read(SINGLE / "q3" / "metrics.json")
    graph = read(SINGLE / "q3" / "workflow.json")
    params = read(SINGLE / "q3" / "sampler.json")["params"]
    records = table(SINGLE / "comparison.csv")
    require({f"q{r['bits']}" for r in records} == {p.parent.name for p in SINGLE.glob("q*/metrics.json")},
            "single-clip checkpoint list")
    for row in records:
        bits = row["bits"]
        path = SINGLE / ("q" + bits)
        metrics = read(path / "metrics.json")
        sampler = read(path / "sampler.json")
        workflow = read(path / "workflow.json")
        events = steps(sampler)
        require(workflow["1"] == graph["1"] and sampler["params"] == params, "single-clip inputs")
        require(sampler["clips"] == 1 and str(sampler["bits"]) == bits, "checkpoint")
        for field in ("noise_sha256", "embedding_file_sha256"):
            require(metrics[field] == reference[field], field)
        require(metrics["success"] and digest(path / "labrador.mp4") == metrics["mp4_sha256"], "MP4")
        same(row["workflow_s"], metrics["workflow_s"], "workflow")
        same(row["sampler_s"], metrics["sample_s"], "sampler")
        same(row["sum_steps_s"], sum(e["seconds"] for e in events), "steps")
        same(row["median_steps_2_16_s"], statistics.median(e["seconds"] for e in events[1:]), "median")
        for field, event_field in (("disk_experts_bytes", "direct_io_bytes"), ("h2d_experts_bytes", "host_to_device_bytes")):
            require(int(row[field]) == sum(e["profile"][event_field] for e in events), field)
        gpu, rss = peaks(path / "telemetry.csv")
        same(row["gpu_gib"], gpu, "peak GPU")
        same(row["rss_gib"], rss, "peak RSS")
        cost = metrics["workflow_s"] * metrics["hourly_usd"] / 3600
        same(cost, row["cost_per_workflow_usd"], "graph cost")
        print(f"Q{bits}, one clip: {metrics['workflow_s']:.2f} s, {gpu:.2f} GiB GPU, USD {cost:.4f}")


def compare_quality():
    folder = ROOT / "rtx-5090-quality"
    verify_files(folder)
    data = read(folder / "measured.json")
    protocol = data["protocol"]
    count = protocol["frames"]
    names = {"q2", "q3", "q4"}
    require(count == 65 and set(data["metrics"]) == set(data["series"]) == names, "quality samples")
    summary = table(folder / "summary.csv")
    frames = table(folder / "frames.csv")
    require(len(summary) == 3 and {row["checkpoint"] for row in summary} == names, "summary CSV")
    require(len(frames) == len(names) * count, "frame CSV")
    pairs = {"flow_residual_mae", "motion_p90_px", "subject_consistency", "background_consistency"}
    audio = {"rms_dbfs", "peak_dbfs", "clipped_fraction", "left_right_corr"}
    images = {"laplacian_variance", "visual_clip_B32", "full_clip_B32", "visual_clip_L14",
              "full_clip_L14", "aesthetic_0_10", "musiq_spaq_0_100", "musiq_native_0_100"}
    for row in summary:
        q = row["checkpoint"]
        require(digest(SINGLE / q / "labrador.mp4") == protocol["video_sha256"][q], q + " quality source")
        prompt = read(SINGLE / q / "workflow.json")["1"]["inputs"]["prompts"]
        require(prompt == protocol["full_prompt"] and prompt.startswith(protocol["visual_prompt"]), "prompt")
        subset = [r for r in frames if r["checkpoint"] == q]
        require(len(subset) == count, q + " length")
        for i, frame in enumerate(subset):
            same(frame["frame"], i + 1, "frame number")
            same(frame["start_s"], i / 12.5, "frame time")
        series = data["series"][q]
        require(set(series) == set(data["metrics"][q]) == pairs | audio | images, "quality fields")
        for key, values in series.items():
            label = f"{q} {key}"
            if key in audio:
                result = values
            else:
                offset = int(key in pairs)
                require(len(values) == count - offset, label + " length")
                if offset:
                    require(subset[0][key] == "", label + " first frame")
                for score, frame in zip(values, subset[offset:]):
                    same(score, frame[key], label + " CSV")
                result = statistics.fmean(values)
            require(math.isfinite(result), label + " finite")
            same(result, data["metrics"][q][key], label + " mean")
            same(result, row[key], label + " summary")
    print("Quality: 3 matched MP4s, 195 frames, 192 frame pairs, 16 measures per clip")


if __name__ == "__main__":
    compare_engines()
    compare_checkpoints()
    compare_quality()
