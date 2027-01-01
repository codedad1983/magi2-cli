"""Model and device changes between text encoding and sampling. No card or weights required."""
import os
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine import give_back, session


class Keys(unittest.TestCase):
    def test_same_size_and_mtime(self):
        with tempfile.TemporaryDirectory() as root:
            paths = [Path(root) / name for name in ("experts", "side", "trunk", "part2")]
            for path in paths:
                path.write_bytes(b"old")
            file = SimpleNamespace(file=SimpleNamespace(parts=[SimpleNamespace(path=p) for p in paths[2:]]))
            index = dict(id="unchanged", files=[paths[0], "", paths[0]], side=paths[1])
            device = torch.device("cuda:1")
            for path in paths:
                key = (None, None, None, None, device, session.weights(file, index))
                c = SimpleNamespace(key=key, index=index, file=file)
                self.assertTrue(session._current(c, device))
                with patch.object(torch.cuda, "current_device", return_value=0):
                    self.assertFalse(session._current(c, "cuda"))
                fresh = Path(root) / "replacement"
                fresh.write_bytes(b"new")
                st = path.stat()
                os.utime(fresh, ns=(st.st_atime_ns, st.st_mtime_ns))
                os.replace(fresh, path)
                self.assertFalse(session._current(c, device))

    def test_unload_during_reservation(self):
        s = session.Session()
        started = threading.Event()
        closed = threading.Event()
        s.warming = True

        def reserve():
            started.set()
            while s.warming:
                if closed.wait(.005):
                    return
            s.loader = SimpleNamespace(close=closed.set)

        s.thread = threading.Thread(target=reserve, daemon=True)
        s.thread.start()
        try:
            self.assertTrue(started.wait(5))
            give_back.give_back(s)
            self.assertTrue(closed.is_set())
            self.assertIsNone(s.thread)
            self.assertIsNone(s.loader)
        finally:
            closed.set()


if __name__ == "__main__":
    unittest.main()
