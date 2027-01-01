"""Offline replica checks. Run with python tests/test_replicas.py."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine import replicas as R


def handle(f):
    if os.name == "nt":
        import msvcrt
        return msvcrt.get_osfhandle(f.fileno())
    return f.fileno()


class Replicas(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        home = patch.object(Path, "home", return_value=self.root)
        home.start()
        self.addCleanup(home.stop)
        self.primary, self.copy, self.other = [self.root / (n + ".safetensors") for n in "abc"]
        self.payload = b"same header and weights"
        for p in (self.primary, self.copy, self.other):
            p.write_bytes(self.payload)

    def volumes(self):
        # Emulate three different volumes while keeping real file IDs and timestamps.
        identify = R._identity

        def identity(fd):
            stamp = identify(fd)
            return (stamp[1], *stamp[1:])

        mock = patch.object(R, "_identity", identity)
        mock.start()
        self.addCleanup(mock.stop)

    def test_registration(self):
        self.volumes()
        self.primary.write_bytes(b"a" * (4 << 20) + b"b")
        self.copy.write_bytes(self.primary.read_bytes())
        self.other.write_bytes(self.primary.read_bytes())
        target = R.register(self.primary, self.copy, self.other)
        self.assertEqual(json.loads(target.read_text())["sha256"], hashlib.sha256(self.primary.read_bytes()).hexdigest())
        with patch.object(R, "_snapshot", wraps=R._snapshot) as snap:
            copies = R.verified(self.primary)
            self.assertEqual(copies, (str(self.copy), str(self.other)))
            self.assertTrue(all(len(a.args) == 1 and not a.kwargs for a in snap.call_args_list))
        with self.primary.open("rb") as p, self.copy.open("rb") as c, self.other.open("rb") as o:
            self.assertTrue(R.matches(copies[0], handle(c), handle(p)))
            self.assertFalse(R.matches(copies[0], handle(o), handle(p)))
            self.assertFalse(R.matches(copies[0], handle(c), handle(o)))
        self.copy.unlink()
        self.assertEqual(R.verified(self.primary), (str(self.other),))
        self.primary.write_bytes(b"truncated")
        self.assertEqual(R.verified(self.primary), ())

    def test_mismatch_and_replacement(self):
        self.volumes()
        self.copy.write_bytes(self.payload[:-1] + b"!")
        with self.assertRaisesRegex(ValueError, "different content"):
            R.register(self.primary, self.copy)
        self.copy.write_bytes(self.payload)
        R.register(self.primary, self.copy)
        copy, = R.verified(self.primary)
        stamp = self.copy.stat()
        self.other.replace(self.copy)
        os.utime(self.copy, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        self.assertFalse(R.verified(self.primary))
        with self.primary.open("rb") as p, self.copy.open("rb") as c:
            self.assertFalse(R.matches(copy, handle(c), handle(p)))
        R.register(self.primary, self.copy)
        self.assertNotEqual(R.key(copy), R.key(R.verified(self.primary)[0]))

    def test_changed_during_hash(self):
        self.volumes()
        snapshot = R._snapshot

        def changed(path, digest=False):
            if path == self.copy and digest:
                self.primary.write_bytes(b"changed")
            return snapshot(path, digest)

        with patch.object(R, "_snapshot", changed), self.assertRaisesRegex(ValueError, "changed"):
            R.register(self.primary, self.copy)
        self.assertFalse(R.verified(self.primary))

    def test_same_volume_and_paths(self):
        for p in (self.primary, self.copy):
            with self.assertRaisesRegex(ValueError, "different volume"):
                R.register(self.primary, p)
        for p in ("//server/weights.safetensors", r"\\server\weights.safetensors", "a/../b.safetensors", "file.txt"):
            with self.assertRaises(ValueError):
                R.register(self.primary, p)
        self.copy.unlink()
        os.link(self.other, self.copy)
        with self.assertRaises(ValueError):
            R.register(self.primary, self.copy)
        if os.name != "nt":
            self.copy.unlink()
            self.copy.symlink_to(self.other)
            with self.assertRaises(ValueError):
                R.register(self.primary, self.copy)

    def test_manifest(self):
        self.volumes()
        target = R.register(self.primary, self.copy)
        data = target.read_bytes()
        with patch.object(os, "replace", side_effect=OSError), self.assertRaises(OSError):
            R.register(self.primary, self.other)
        self.assertEqual(target.read_bytes(), data)
        self.assertEqual(list(target.parent.iterdir()), [target])
        # Ignore a model-adjacent manifest even if it is otherwise valid.
        Path(str(self.primary) + ".replicas.json").write_bytes(data)
        target.unlink()
        self.assertFalse(R.verified(self.primary))
        target.touch(mode=0o600)
        for bad in (b"{", b'{"files":null}', b"x" * 70000):
            target.write_bytes(bad)
            self.assertFalse(R.verified(self.primary))
        if os.name != "nt":
            target.write_bytes(data)
            self.assertTrue(R.verified(self.primary))
            target.parent.chmod(0o755)
            self.assertFalse(R.verified(self.primary))


if __name__ == "__main__":
    unittest.main()
