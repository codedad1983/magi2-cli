"""Benchmark the per-project MAGI-2 command-line wrappers under identical settings.

Implemented and runnable with the checkpoints in ``models/magi-2``:
  - ``alisson``  -> cli.py        (upstream MAGI-2-ComfyUI)
  - ``atomic``   -> cli_atomic.py (upstream ComfyUI-MAGI2-Atomic)

Use ``--compare-only`` to merge already-written report JSON files without re-running.

Example:
  python bench_upstreams.py --projects alisson,atomic
  python bench_upstreams.py --compare-only --reports outputs/bench/alisson.json outputs/bench/atomic.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = str(ROOT / "python" / "python.exe")
if not Path(PY).is_file():
    PY = sys.executable

PROJECTS = {
    "alisson": {
        "script": "cli.py",
        "label": "MAGI-2-ComfyUI (Alisson)",
    },
    "atomic": {
        "script": "cli_atomic.py",
        "label": "ComfyUI-MAGI2-Atomic",
    },
    "feihou": {
        "script": "cli_feihou.py",
        "label": "ComfyUI-FeiHou-Easy-MAGI2",
    },
    "mamad": {
        "script": "cli_mamad.py",
        "label": "ComfyUI-MAGI2-Mamad",
    },
}

# Projects whose CLIs cannot run with the local checkpoints / runtime (reported, not run).
BLOCKED = {
    "wrapper": "ComfyUI-MAGI2Wrapper: 本地 qtip_tcq_2bit / int8_convrot 主权重格式不支持（需 INT4/NVFP4/W4A8/INT8/SN-QTIP-LDLQ 权重）",
    "wf": "WF-MAGI2: 仅支持 BF16 / INT4 ConvRot / NVFP4 / W4A8 / INT8 Tensorwise，本地主权重为 QTIP TCQ 2-bit",
    "hmai": "Magi2-ComfyUI-HmAI: 仅支持 INT4-ConvRot（cat 说明为唯一格式），本地主权重为 QTIP TCQ 2-bit",
}


def _common_args(a, name: str = "") -> list[str]:
    args = [
        "--prompt", a.prompt,
        "--width", str(a.width), "--height", str(a.height),
        "--fps", str(a.fps), "--seconds", str(a.seconds),
        "--steps", str(a.steps), "--seed", str(a.seed),
        "--sampler", "euler",
    ]
    if name in ("alisson", "atomic"):  # FeiHou/Mamad keep their own auto tiering defaults
        args += ["--vram-gb", str(a.vram_gb), "--ram-gb", str(a.ram_gb)]
    return args


def run_one(name: str, a, out_dir: Path) -> dict:
    spec = PROJECTS[name]
    out_dir.mkdir(parents=True, exist_ok=True)
    mp4 = out_dir / f"{name}.mp4"
    rep = out_dir / f"{name}_report.json"
    log = out_dir / f"{name}.log"
    cmd = [PY, str(ROOT / spec["script"])]
    if name == "alisson":
        cmd += ["generate"]
    args = _common_args(a, name)
    if a.image:
        args += ["--image", a.image]
    cmd += args + ["--output", str(mp4), "--report-json", str(rep)]
    t0 = time.time()
    with open(log, "w", encoding="utf-8") as fh:
        proc = subprocess.run(cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT)
    return {
        "project": name, "label": spec["label"], "script": spec["script"],
        "exit_code": proc.returncode, "wall_sec": round(time.time() - t0, 2),
        "report": str(rep), "mp4": str(mp4), "log": str(log),
    }


def _extract(report_path: Path) -> dict:
    d = json.loads(Path(report_path).read_text(encoding="utf-8"))
    t = d.get("timings_sec") or {}
    name = d.get("project") or Path(report_path).stem
    if "text_encode" in t:  # alisson CLI schema
        timings = {
            "text": t.get("text_encode", 0.0), "first_frame": t.get("first_frame", 0.0),
            "denoise": t.get("denoise", 0.0), "decode": t.get("decode", 0.0),
            "mux": t.get("mux", 0.0), "total": t.get("total", 0.0),
        }
        attn = d.get("attention_backend")
    else:  # atomic CLI schema
        timings = {
            "text": t.get("text_sec", 0.0), "first_frame": t.get("first_frame_sec", 0.0),
            "denoise": t.get("denoise_sec", 0.0), "decode": t.get("decode_sec", 0.0),
            "mux": t.get("mux_sec", 0.0), "total": t.get("total_sec", 0.0),
        }
        attn = d.get("attention_backend")
    return {
        "project": name, "timings_sec": timings, "peak_vram_gib": d.get("peak_vram_gib"),
        "attention_backend": attn, "report": str(report_path),
        "settings": {k: d.get(k) for k in ("width", "height", "fps", "seconds", "steps", "seed", "sampler", "cache_mode")},
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--projects", default="alisson,atomic")
    ap.add_argument("--prompt", default="A red fox runs across fresh snow at sunrise, cinematic wide shot, natural light, crisp stereo snow ambience.")
    ap.add_argument("--image", default=None)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=352)
    ap.add_argument("--fps", type=float, default=12.5)
    ap.add_argument("--seconds", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--vram-gb", type=float, default=28.0)
    ap.add_argument("--ram-gb", type=float, default=150.0)
    ap.add_argument("--out-dir", default=str(ROOT / "outputs" / "bench"))
    ap.add_argument("--compare-only", action="store_true")
    ap.add_argument("--reports", nargs="*", default=None)
    ap.add_argument("--summary", default=None)
    a = ap.parse_args(argv)

    out_dir = Path(a.out_dir)
    summary_path = Path(a.summary) if a.summary else out_dir / "summary.json"
    results = []
    if a.compare_only:
        reports = a.reports or sorted(str(p) for p in out_dir.glob("*_report.json"))
        results = [_extract(Path(p)) for p in reports]
    else:
        for name in [p.strip() for p in a.projects.split(",") if p.strip()]:
            if name in BLOCKED:
                print(f"[skip] {BLOCKED[name]}")
                continue
            if name not in PROJECTS:
                print(f"[skip] unknown project {name}")
                continue
            run = run_one(name, a, out_dir)
            print(f"[run] {name}: exit={run['exit_code']} wall={run['wall_sec']}s")
            if run["exit_code"] == 0 and Path(run["report"]).is_file():
                results.append(_extract(Path(run["report"])))

    results.sort(key=lambda r: r["timings_sec"]["total"] or 1e9)
    print("\n%-16s %8s %8s %10s %8s %8s %8s %10s" % (
        "project", "text", "1st", "denoise", "decode", "mux", "total", "peakGiB"))
    for r in results:
        t = r["timings_sec"]
        print("%-16s %8.1f %8.1f %10.1f %8.1f %8.1f %8.1f %10.2f" % (
            r["project"][:16], t["text"], t["first_frame"], t["denoise"], t["decode"], t["mux"], t["total"],
            r["peak_vram_gib"] or 0.0))
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps({"settings": {
        "width": a.width, "height": a.height, "fps": a.fps, "seconds": a.seconds,
        "steps": a.steps, "seed": a.seed, "vram_gb": a.vram_gb, "ram_gb": a.ram_gb,
    }, "results": results, "blocked": BLOCKED}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nsummary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
