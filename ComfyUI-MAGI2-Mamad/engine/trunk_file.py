"""A trunk whose layers can be read one by one from the SSD, for weights files that hold it packed (QTIP Mix, 4-bit, INT4 ConvRot, EntroPack).

The card makes our INT8 form of such a trunk while it loads. Where neither the card nor the RAM has room for all layers, that form is written to the SSD once, layer by layer,
and trunk.Feed reads from there in every step. The bytes are those that the layers would have in RAM, so the clip is the same. One such file is kept, of the last weights that needed it."""
import hashlib
import json
import logging
import os
import shutil
import struct

import torch

from . import system
from .files import SafeFile
from .layout import LAYERS

log = logging.getLogger("MAGI-2 Home")
SPARE = 10e9                                                      # bytes of the drive that stay free
PAGE = 4096


def folder():
    """In ComfyUI's user folder. None without ComfyUI."""
    try:
        import folder_paths
        return os.path.join(folder_paths.get_user_directory(), "magi2_home", "trunk")
    except (ImportError, AttributeError):
        return None


def _layers(file):
    """[the keys of every layer], in the order of the file."""
    result = [[] for _ in range(LAYERS)]
    for key in file.at:
        if key.startswith("block.layers."):
            result[int(key.split(".")[2])].append(key)
    return result


def _path(file, where):
    stamps = [(os.path.realpath(p.path), os.path.getsize(p.path), os.stat(p.path).st_mtime_ns) for p in file.file.parts]
    return os.path.join(where, hashlib.sha256(repr((1, stamps)).encode()).hexdigest()[:16] + ".safetensors")


def _open(path):
    try:
        made = SafeFile(path)
        return made if made.complete else None
    except (OSError, ValueError, KeyError):
        return None


def there(file, where=None):
    """The file, if it was written before."""
    where = where or folder()
    return _open(_path(file, where)) if where else None


def possible(file, where=None):
    """Whether it is there, or the drive has room for it."""
    where = where or folder()
    if not where or not hasattr(getattr(file, "file", None), "parts"):
        return False
    try:
        if there(file, where):
            return True
        os.makedirs(where, exist_ok=True)
        old = sum(os.path.getsize(os.path.join(where, n)) for n in os.listdir(where) if n.endswith((".safetensors", ".new")))        # goes away before
        return shutil.disk_usage(where).free + old >= sum(file.at[k][3] for keys in _layers(file) for k in keys) + SPARE
    except OSError:
        return False


def source(file, device, check=lambda: None, where=None):
    """Where single layers can be read: `file` itself, or its INT8 form on the SSD, which is written now if it is not there yet."""
    if isinstance(file, SafeFile) or not hasattr(getattr(file, "file", None), "parts"):
        return file
    where = where or folder()
    made = there(file, where)
    if made:
        return made
    os.makedirs(where, exist_ok=True)
    for name in os.listdir(where):
        if name.endswith((".safetensors", ".new")):
            os.remove(os.path.join(where, name))
    path, layers, header, at = _path(file, where), _layers(file), {}, 0
    for keys in layers:
        for key in keys:
            dtype, shape, _, size = file.at[key]
            header[key] = dict(dtype=dtype, shape=list(shape), data_offsets=[at, at + size])
            at += size
    log.info("Neither the card nor the RAM has room for the whole trunk, so its layers are written to the SSD once: %.0f GB in %s. Every step reads them there.", at / 1e9, where)
    head = json.dumps(header).encode()
    head += b" " * (-(8 + len(head)) % PAGE)                      # the layers begin at a whole page
    try:
        with open(path + ".new", "wb", buffering=0) as f:
            f.write(struct.pack("<Q", len(head)) + head)
            for keys in layers:
                check()
                start = min((header[k]["data_offsets"][0] for k in keys), default=0)
                room = torch.empty(sum(file.at[k][3] for k in keys), dtype=torch.uint8)
                place = {k: room[header[k]["data_offsets"][0] - start:header[k]["data_offsets"][1] - start] for k in keys}
                file.load(device, check, keys=keys, place=place.get)
                left = memoryview(room.numpy())
                while len(left):                                  # Linux writes at most 2 GB at once
                    left = left[f.write(left[:1 << 30]):]
                os.fsync(f.fileno())
                system.forget(f.fileno())                         # else the file cache holds what just left the RAM
                del room, place, left
        system.replace(path + ".new", path)
    except BaseException:
        try:
            os.remove(path + ".new")
        except OSError:
            pass
        raise
    return SafeFile(path)
