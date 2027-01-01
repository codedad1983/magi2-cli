"""Run the MAGI-2 text encoder with its own Transformers and GGUF versions."""

from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
import tempfile

PLUGIN = Path(__file__).resolve().parent


def _temp_root():
    override = os.environ.get("WF_MAGI2_TEMP_DIR", "").strip()
    if override:
        directory = Path(os.path.expandvars(override)).expanduser()
    else:
        from folder_paths import get_temp_directory
        directory = Path(get_temp_directory())
    try:
        directory.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise OSError("WF-MAGI2 无法创建编码临时目录，请检查 ComfyUI 临时目录或 WF_MAGI2_TEMP_DIR。") from exc
    return directory.resolve()


def encode_text(path, prompt, device, interrupt, *, progress, roots, references):
    import torch
    from safetensors.torch import load_file

    interrupt()
    with tempfile.TemporaryDirectory(prefix="magi2-text-", dir=_temp_root()) as temp:
        work = Path(temp)
        request = dict(path=str(path), prompt=prompt, device=str(device), roots=list(map(str, roots)))
        (work / "request.json").write_text(json.dumps(request, ensure_ascii=False), encoding="utf-8")
        if references:
            groups = []
            media_bytes = 0
            for group in references.groups:
                values = {"kind": group.kind, "video_fps": group.video_fps}
                for key in ("image", "video_frames"):
                    array = getattr(group, key)
                    if array is not None:
                        values[key] = torch.as_tensor(array)
                        media_bytes += values[key].nbytes
                if group.audio is not None:
                    values["audio"] = vars(group.audio)
                    media_bytes += group.audio.waveform.nbytes
                groups.append(values)
            # The serialized reference payload must fit before the worker can start.
            free = shutil.disk_usage(work).free
            if free < media_bytes:
                raise OSError(f"参考素材临时文件至少需要 {media_bytes / 2**20:.1f} MiB，"
                              f"当前可用 {free / 2**20:.1f} MiB。请设置 WF_MAGI2_TEMP_DIR 到空间充足的盘。")
            torch.save(groups, work / "references.pt")

        with (work / "encoder.log").open("w", encoding="utf-8") as log:
            process = subprocess.Popen(
                [sys.executable, "-I", "-B", "-u", "-X", "utf8", str(PLUGIN / "isolated_encode.py"), temp],
                stdin=subprocess.DEVNULL, stdout=log, stderr=log, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            try:
                step = 0
                while process.poll() is None:
                    interrupt()
                    counter = work / "layers"
                    if counter.exists() and (done := counter.stat().st_size) > step:
                        step = done
                        progress(step, 62)
                    try:
                        process.wait(timeout=0.25)
                    except subprocess.TimeoutExpired:
                        continue
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
        if process.returncode:
            detail = (work / "encoder.log").read_text(encoding="utf-8", errors="replace")
            raise RuntimeError(f"MAGI-2 text encoder exited {process.returncode}\n{detail[-4000:]}")
        interrupt()
        progress(62, 62)
        return load_file(str(work / "encoding.safetensors"), device="cpu")["features"]


def run_worker(work):
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", TRANSFORMERS_OFFLINE="1",
                      TOKENIZERS_PARALLELISM="false", DO_NOT_TRACK="1")
    sys.path.insert(0, str(PLUGIN))
    from backend.local_runtime import private_site, windows_x64
    if windows_x64():
        sys.path.insert(0, str(private_site("text")))
    else:
        import importlib.metadata as metadata
        if not metadata.version("transformers").startswith("5.17.") or not metadata.version("gguf").startswith("0.19."):
            raise RuntimeError("MAGI-2 text worker needs Transformers 5.17.x and GGUF 0.19.x outside Windows x64.")
    import torch
    from safetensors.torch import save_file
    from backend.text import encode_text as upstream_encode

    request = json.loads((work / "request.json").read_text(encoding="utf-8"))
    request["roots"] = [Path(d) for d in request["roots"]]
    request["device"] = torch.device(request["device"])
    media = work / "references.pt"
    if media.exists():
        from backend.references import AudioTrack, ReferenceGroup, ReferenceBundle

        groups = []
        for values in torch.load(media, weights_only=True, map_location="cpu"):
            for key in ("image", "video_frames"):
                if key in values:
                    values[key] = values[key].numpy()
            if "audio" in values:
                values["audio"] = AudioTrack(**values["audio"])
            groups.append(ReferenceGroup(**values))
        request["references"] = ReferenceBundle(tuple(groups))
    with (work / "layers").open("wb", buffering=0) as count:
        def update(done, total):
            count.write(b".")

        features = upstream_encode(**request, progress=update)
    save_file({"features": features.contiguous()}, str(work / "encoding.safetensors"))


if __name__ == "__main__":
    run_worker(Path(sys.argv[1]))

