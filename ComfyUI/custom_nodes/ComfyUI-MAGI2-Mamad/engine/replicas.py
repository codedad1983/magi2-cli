"""Opt in per file with python engine/replicas.py PRIMARY COPY [COPY].

Only the CLI hashes weights and writes manifests. Trust the user's private home
directory, never a manifest shipped with a model. Use local, immutable files.
Volume IDs cannot distinguish partitions on one SSD from separate SSDs, and
a POSIX path can hide a network mount. Metadata checks are not a defence
against an attacker controlling the filesystem.
"""
import hashlib
import json
import os
from pathlib import Path
import stat
import tempfile


def _local(path):
    raw = os.fspath(path)
    if not isinstance(raw, str) or raw.startswith(("//", "\\")) or "://" in raw or ".." in Path(raw).parts:
        raise ValueError("use a local path without '..'")
    path = Path(os.path.abspath(raw))
    if os.name == "nt":
        import ctypes
        if (len(path.drive) != 2 or ":" in str(path)[2:] or
                ctypes.windll.kernel32.GetDriveTypeW(path.anchor) != 3):
            raise ValueError("use a local fixed drive")
    return path


def _model(path):
    path = _local(path)
    if path.suffix.lower() != ".safetensors" and path.name != "planes.bin":
        raise ValueError("expected a .safetensors file or planes.bin")
    return path


def _plain(path, directory=False):
    for part in (*reversed(path.parents), path):
        s = part.lstat()
        if stat.S_ISLNK(s.st_mode) or getattr(s, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise ValueError(f"links are not supported: {part}")
    if not (stat.S_ISDIR(s.st_mode) if directory else stat.S_ISREG(s.st_mode) and s.st_nlink == 1):
        raise ValueError(f"expected a plain {'directory' if directory else 'file'}: {path}")
    return s


def _manifest(primary, create=False):
    root = _local(Path.home()) / ".magi2-replicas"
    if create:
        _plain(root.parent, directory=True)
        root.mkdir(mode=0o700, exist_ok=True)
    s = _plain(root, directory=True)
    if os.name != "nt" and (s.st_uid != os.getuid() or s.st_mode & 0o077):
        raise ValueError(f"{root} must be private to the current user")
    name = hashlib.sha256(os.fsencode(os.path.normcase(primary))).hexdigest()
    return root / (name + ".json")


def _identity(fd):
    if os.name == "nt":
        import ctypes as c

        def info(kind, size):
            buf = c.create_string_buffer(size)
            if not c.windll.kernel32.GetFileInformationByHandleEx(c.c_void_p(fd), kind, buf, size):
                raise c.WinError()
            return buf.raw

        # FILE_ID_INFO, FILE_BASIC_INFO and FILE_STANDARD_INFO. Python's
        # st_ctime on Windows is creation time, not NTFS change time.
        import struct
        volume, number = struct.unpack("<Q16s", info(18, 24))
        modified, changed = struct.unpack_from("<qq", info(0, 40), 16)
        size, links, deleting, directory = struct.unpack_from("<qI??", info(1, 24), 8)
        if links != 1 or deleting or directory or not any(number):
            raise ValueError("unusable Windows file")
        return volume, number.hex(), size, modified, changed
    s = os.fstat(fd)
    if not stat.S_ISREG(s.st_mode) or s.st_nlink != 1 or not s.st_ino:
        raise ValueError("unusable file")
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def _open(path):
    _plain(path)
    flags = getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    return open(path, "rb", buffering=0, opener=lambda p, f: os.open(p, f | flags))


def _snapshot(path, digest=False):
    with _open(path) as f:
        fd = f.fileno()
        if os.name == "nt":
            import msvcrt
            fd = msvcrt.get_osfhandle(fd)
        stamp = _identity(fd)
        if stamp[2] <= 0:
            raise ValueError(f"empty file: {path}")
        if not digest:
            return stamp
        h = hashlib.sha256()
        while block := f.read(4 << 20):
            h.update(block)
        if f.tell() != stamp[2] or stamp != _identity(fd):
            raise ValueError(f"file changed during verification: {path}")
        return stamp, h.hexdigest()


def register(primary, *copies):
    """Stream each file once. A failed registration leaves the old manifest intact."""
    if len(copies) not in (1, 2):
        raise ValueError("supply one or two copies")
    paths = [_model(p) for p in (primary, *copies)]
    stamps = [_snapshot(p) for p in paths]
    if len({s[0] for s in stamps}) != len(paths):
        raise ValueError("each file must be on a different volume")
    if len({s[2] for s in stamps}) != 1:
        raise ValueError("sizes differ")
    digest = None
    for p, stamp in zip(paths, stamps):
        current, sha = _snapshot(p, digest=True)
        if current != stamp or (digest and sha != digest):
            raise ValueError(f"changed or different content: {p}")
        digest = sha
    if stamps != [_snapshot(p) for p in paths]:
        raise ValueError("files changed during verification")
    target = _manifest(paths[0], create=True)
    data = dict(version=1, sha256=digest, files=list(zip(map(str, paths), stamps)))
    f = tempfile.NamedTemporaryFile(dir=target.parent, delete=False)
    try:
        with f:
            f.write(json.dumps(data).encode())
            f.flush()
            os.fsync(f.fileno())
        os.replace(f.name, target)
    finally:
        Path(f.name).unlink(missing_ok=True)
    return target


class _Copy(str):
    """Keep immutable verification snapshots with each path, local to this loader."""


def key(copy):
    return str(copy), copy.stamp, copy.primary


def unchanged(copy, primary_fd):
    try:
        return _identity(primary_fd) == copy.primary
    except (OSError, ValueError, OverflowError):
        return False


def matches(copy, fd, primary_fd):
    """Check both open_direct descriptors (native HANDLEs on Windows)."""
    try:
        return isinstance(copy, _Copy) and _identity(fd) == copy.stamp and _identity(primary_fd) == copy.primary
    except (OSError, ValueError, OverflowError):
        return False


def verified(primary):
    """Return up to two validated paths. Never scan directories or hash model data."""
    errors = (OSError, ValueError, TypeError, KeyError, IndexError, RecursionError, OverflowError, RuntimeError)
    try:
        primary = _model(primary)
        with _open(_manifest(primary)) as f:
            info = os.fstat(f.fileno())
            if os.name != "nt" and (info.st_uid != os.getuid() or info.st_mode & 0o077):
                return ()
            if info.st_size > 65536:
                return ()
            data = json.loads(f.read(65537))
        if not isinstance(data["sha256"], str) or len(bytes.fromhex(data["sha256"])) != 32:
            return ()
        files = data["files"]
        if data["version"] != 1 or not isinstance(files, list) or len(files) not in (2, 3):
            return ()
        name, stamp = files[0]
        if name != str(primary) or tuple(stamp) != _snapshot(primary):
            return ()
    except errors:
        return ()
    result, volumes = [], {stamp[0]}
    for entry in files[1:]:
        try:
            name, saved = entry
            path = _model(name)
            if str(path) != name or saved[0] in volumes or saved[2] != stamp[2] or tuple(saved) != _snapshot(path):
                continue
            copy = _Copy(name)
            copy.primary, copy.stamp = tuple(stamp), tuple(saved)
            result.append(copy)
            volumes.add(saved[0])
        except errors:
            continue
    return tuple(result)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("primary", metavar="PRIMARY")
    parser.add_argument("copies", nargs="+", metavar="COPY")
    args = parser.parse_args()
    try:
        print("Verified copies. Manifest saved to", register(args.primary, *args.copies))
    except (OSError, ValueError) as error:
        parser.error(str(error))
