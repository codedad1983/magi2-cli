"""Fetch the exact WF-MAGI2 wheels for a source checkout. Never invoke pip or import binaries."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import sysconfig
import tempfile
from urllib.parse import quote
from urllib.request import urlopen

VENDOR = Path(__file__).resolve().parent / "vendor"


def source(name):
    if name.startswith("sageattention-"):
        return ("https://github.com/woct0rdho/SageAttention/releases/download/"
                "v2.2.0-windows.post6/" + quote(name))
    project, version = name.split("-", 2)[:2]
    with urlopen(f"https://pypi.org/pypi/{quote(project)}/{quote(version)}/json", timeout=35) as response:
        candidates = json.load(response)["urls"]
    url, = [entry["url"] for entry in candidates if entry["filename"] == name]
    if not url.startswith("https://files.pythonhosted.org/"):
        raise ValueError("Unexpected download source")
    return url


def verify(path, digest):
    if not path.is_file():
        return False
    value = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest() == digest


def fetch(path, digest):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as work:
        temp = Path(work) / path.name
        with urlopen(source(path.name), timeout=90) as response, temp.open("wb") as file:
            for chunk in iter(lambda: response.read(1024 * 1024), b""):
                file.write(chunk)
        if not verify(temp, digest):
            raise ValueError(f"SHA256 mismatch for {path.name}. Nothing installed.")
        os.replace(temp, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="Prepare all Windows x64 CPython 3.10-3.14 wheels.")
    parser.add_argument("--check", action="store_true", help="Verify local files only. Never use the network.")
    args = parser.parse_args()
    groups = json.loads((VENDOR / "wheels.json").read_text(encoding="utf-8"))
    if not args.all:
        if (sys.platform != "win32" or sysconfig.get_platform() != "win-amd64"
                or sys.implementation.name != "cpython" or sysconfig.get_config_var("Py_GIL_DISABLED")
                or not (3, 10) <= sys.version_info[:2] <= (3, 14)):
            parser.error("Use the Windows x64 ComfyUI Python (standard CPython 3.10-3.14).")
        minor = sys.version_info.minor
        chosen = ["text", f"text3{minor}", "sol3" + str(min(minor, 12)), "sage"]
        groups = {k: groups[k] for k in chosen}
    errors = 0
    for group, wheels in groups.items():
        for name, digest in wheels.items():
            if Path(name).name != name or not name.endswith(".whl"):
                raise ValueError("Invalid wheel name")
            path = (VENDOR / "sol" if group.startswith("sol") else VENDOR) / name
            try:
                if not verify(path, digest):
                    if args.check:
                        raise ValueError("Missing or invalid checksum")
                    print("Downloading", name, flush=True)
                    fetch(path, digest)
                print("OK", name)
            except (OSError, ValueError, KeyError) as error:
                errors += 1
                print("FAILED", name, error, file=sys.stderr)
    if errors:
        raise SystemExit(f"{errors} file(s) unavailable. Check your connection or use the full Windows archive.")
    print("Verified. No system packages were installed.")


if __name__ == "__main__":
    main()
