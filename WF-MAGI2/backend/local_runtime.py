"""Offline, versioned per-user wheel cache. Never install packages into the host."""
from functools import lru_cache
from hashlib import sha256
import importlib.util
import io
import json
import logging
import os
from pathlib import Path
import platform
import sys
import sysconfig
import zipfile

VENDOR = Path(__file__).resolve().parents[1] / "vendor"
log = logging.getLogger(__name__)


def windows_x64():
    return (sys.platform == "win32" and sys.implementation.name == "cpython"
            and sys.version_info >= (3, 10) and platform.machine().lower() in {"amd64", "x86_64"}
            and sys.maxsize > 2**32 and not sysconfig.get_config_var("Py_GIL_DISABLED"))


def private_site(group):
    """Publish a per-user cache only after every wheel verifies."""
    groups = json.loads((VENDOR / "wheels.json").read_text("utf-8"))
    manifest = groups[group].copy()
    if group == "text":
        version = f"text{sys.version_info.major}{sys.version_info.minor}"
        if version not in groups:
            raise ImportError("WF-MAGI2 text encoding supports standard CPython 3.10 to 3.14 on Windows x64.")
        manifest.update(groups[version])
    stamp = sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    base = Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "WF-MAGI2-Auto"
    site = base / (group + "-" + stamp[:16])
    marker = site / ".complete"
    if marker.is_file() and marker.read_text("ascii") == stamp:
        return site
    base.mkdir(parents=True, exist_ok=True)
    # Use the lock shipped with PyTorch. Concurrent cold starts share a
    # single writer, even on Windows profile volumes that reject renames.
    from filelock import FileLock
    with FileLock(str(base / (site.name + ".lock"))):
        if marker.is_file() and marker.read_text("ascii") == stamp:
            return site
        site.mkdir(exist_ok=True)
        for name, digest in manifest.items():
            if Path(name).name != name or not name.endswith(".whl"):
                raise ValueError("Invalid MAGI-2 wheel name")
            sol = group.startswith("sol")
            path = (VENDOR / "sol" if sol else VENDOR) / name
            if not path.is_file():
                raise ImportError(f"Missing {name}. Use the full WF-MAGI2 Windows package or run "
                                  "fetch_wheels.py once with ComfyUI's Python.")
            content = path.read_bytes()
            if sha256(content).hexdigest() != digest:
                raise ValueError(f"Damaged MAGI-2 wheel: {name}. Extract the complete archive again.")
            with zipfile.ZipFile(io.BytesIO(content)) as wheel:
                for item in wheel.infolist():
                    if (item.filename.startswith("/") or ".." in item.filename.split("/")
                            or ":" in item.filename or "\\" in item.filename):
                        raise ValueError("Unsafe MAGI-2 wheel member")
                # The SOL extension is self-contained. Never import its bundled HIP backend
                # or replace the host's comfy_kitchen, Python code or registry.
                members = None
                if sol:
                    members = [n for n in wheel.namelist() if n.startswith("comfy_kitchen/backends/cuda/_C.")
                               and n.endswith(".pyd")]
                    if len(members) != 1:
                        raise ImportError("Expected exactly one SOL CUDA extension")
                wheel.extractall(site, members=members)
        marker.write_text(stamp, encoding="ascii")
    return site


@lru_cache(maxsize=1)
def sage_core():
    """Use an existing Sage installation. Never load two copies of its torch extension."""
    if "sageattention" in sys.modules or importlib.util.find_spec("sageattention") is not None:
        from sageattention import core
        return core
    import torch
    from packaging.version import Version

    # This post6 wheel uses both CPython abi3 and the stable LibTorch ABI.
    # Keep the distribution's CUDA build and GPU/kernel checks independent.
    if (not windows_x64() or torch.version.cuda != "13.0"
            or Version(torch.__version__.split("+", 1)[0]) < Version("2.10")):
        raise ImportError("Bundled SageAttention needs Windows x64, standard CPython 3.10+, "
                          "PyTorch 2.10+ and CUDA 13.0")
    if importlib.util.find_spec("triton") is None:
        raise ImportError("SageAttention needs Triton. See the MAGI-2 installation notes.")
    init = private_site("sage") / "sageattention" / "__init__.py"
    # Keep the wheel out of sys.path. Use its normal module name to avoid a
    # second registration if another plugin subsequently imports SageAttention.
    spec = importlib.util.spec_from_file_location("sageattention", init)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        if sys.modules.get(spec.name) is module:
            del sys.modules[spec.name]
        raise
    log.info("[WF-MAGI2] loaded bundled SageAttention | Python %s | torch %s | CUDA %s",
             platform.python_version(), torch.__version__, torch.version.cuda)
    return module.core
