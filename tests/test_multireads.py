"""CPU checks for the reader queue. Run with python tests/test_multireads.py."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine import loader as L, replicas
from engine.one_size import PART, OneSizeLoader


class Reader:
    """Defer writes until wait_for. Use offsets into a bytearray as fake pointers."""
    def __init__(self):
        self.data = {fd: bytes(range(64)) for fd in (10, 11, 12, 13)}
        self.ram = bytearray(b"?" * 64)
        self.jobs, self.waited = [], []

    def submit(self, fds, n, at, size, to, threads):
        self.jobs.append([(fds[at[i] // L.FILE], at[i] % L.FILE, size[i], to[i]) for i in range(n.value)])
        return len(self.jobs) - 1

    def wait_for(self, job):
        self.waited.append(job)
        failed = False
        for fd, at, size, to in self.jobs[job]:
            data = self.data[fd][at:at + size]
            failed |= len(data) != size
            self.ram[to:to + len(data)] = data
        return failed


class MultiReads(unittest.TestCase):
    def start_patch(self, mock):
        self.addCleanup(mock.stop)
        return mock.start()

    def setUp(self):
        self.lib = Reader()
        self.stamps = {fd: (fd, 1, 64, 0, 0) for fd in self.lib.data}
        self.stamps[13] = self.stamps[10]  # another open handle to the primary
        self.copies = []
        for fd in (11, 12):
            copy = replicas._Copy(str(fd))
            copy.primary, copy.stamp = self.stamps[10], self.stamps[fd]
            self.copies.append(copy)
        self.start_patch(patch.object(replicas, "_identity", self.stamps.__getitem__))
        self.verified = self.start_patch(patch.object(replicas, "verified", return_value=self.copies))
        self.open = self.start_patch(patch.object(L, "open_direct", side_effect=lambda path: (int(path), True)))
        self.close = self.start_patch(patch.object(L, "close_file"))
        self.start_patch(patch.object(L, "forget"))
        self.fds = [10]
        self.pieces = [(12, 4, 8), (4, 4, 16), (20, 4, 12)]
        self.expected = bytes([12, 13, 14, 15, 20, 21, 22, 23, 4, 5, 6, 7])

    def readers(self):
        return L._readers(self.lib, self.fds, 2, ["10"])

    def test_primary_only(self):
        self.verified.return_value = ()
        reads = self.readers()
        self.assertIs(type(reads), L.Reads)
        self.open.assert_not_called()
        reads.submit(self.pieces)
        reads.wait()
        self.assertEqual(self.lib.ram[8:20], self.expected)

    def test_open_failure_and_buffered_copy(self):
        self.open.side_effect = [OSError(), (12, False)]
        self.assertIs(type(self.readers()), L.Reads)
        self.assertEqual(self.fds, [10])
        self.close.assert_called_once_with(12)

    def test_two_drives_across_jobs(self):
        self.verified.return_value = self.copies[:1]
        reads = self.readers()
        for i in range(4):
            self.assertEqual(reads.submit([(10 + i, 1, 1 + i)]), 1)
        self.assertEqual([job[0][0] for job in self.lib.jobs], [10, 11, 10, 11])
        self.assertFalse(self.lib.waited)
        for i in range(4):
            reads.wait()
            self.assertEqual(self.lib.waited, list(range(i + 1)))
            self.assertEqual(self.lib.ram[i + 1], 10 + i)

    def test_three_drives_with_repeated_file_and_missing_slot(self):
        fds = [10, -1, 13]
        reads = L._readers(self.lib, fds, 2, ["10", None, "10"])
        self.assertEqual(fds, [10, -1, 13, 11, 12])
        self.assertEqual(self.open.call_count, 2)
        for slot in (2, 0):
            reads.submit([(slot * L.FILE + at, size, to) for at, size, to in self.pieces])
            reads.wait()
            self.assertEqual(self.lib.jobs[-1], [(fds[slot], 12, 4, 8), (11, 4, 4, 16), (12, 20, 4, 12)])
            self.assertEqual(self.lib.ram[8:20], self.expected)

    def test_one_size_clips_cached_prefix_and_tail(self):
        # The last partial page is handled separately by _fill_side.
        page = L.PAGE
        segment = (L.FILE + page, 0, 7, 2 * PART + page, 0, 2 * PART)
        model = SimpleNamespace(index={"segments": [[segment]]}, ends=[0, page + 2 * PART])
        pieces = OneSizeLoader._reads(model, 0, page, 2 * PART + page, 32)
        self.assertEqual(pieces, [(L.FILE + 2 * page, PART, 32),
                                  (L.FILE + 2 * page + PART, PART - page, 32 + PART)])

    def test_unregistered_file_is_not_remapped(self):
        self.verified.side_effect = [self.copies, ()]
        reads = L._readers(self.lib, [10, 13], 2, ["10", "13"])
        reads.submit([(0, 1, 1), (L.FILE + 4, 2, 2), (6, 3, 4)])
        reads.wait()
        self.assertEqual(self.lib.jobs[0], [(10, 0, 1, 1), (13, 4, 2, 2), (11, 6, 3, 4)])

    def test_short_read_refills_entire_job_and_disables_copies(self):
        reads = self.readers()
        self.lib.data[11] = b"xxxxxx"
        self.lib.data[12] = b"z" * 64
        reads.submit(self.pieces)
        reads.submit([(at, n, to + 20) for at, n, to in self.pieces])
        reads.wait()
        self.assertEqual(self.lib.waited, [0, 2])
        self.assertEqual(self.lib.ram[8:20], self.expected)
        self.assertTrue(reads.drain())
        self.assertEqual(self.lib.ram[28:40], self.expected)
        reads.submit(self.pieces)
        reads.wait()
        self.assertEqual(self.lib.jobs[-1], [(10, *p) for p in self.pieces])

    def test_changed_replica_after_submit(self):
        reads = self.readers()
        reads.submit(self.pieces)
        self.lib.data[12] = b"x" * 64
        self.stamps[12] = (12, 1, 64, 1, 1)
        reads.wait()
        self.assertEqual(self.lib.ram[8:20], self.expected)
        self.assertEqual(self.lib.waited, [0, 1])

    def test_changed_primary_is_fatal(self):
        reads = self.readers()
        reads.submit(self.pieces)
        self.stamps[10] = (10, 1, 64, 1, 1)
        with self.assertRaises(OSError):
            reads.wait()
        self.assertEqual(self.lib.waited, [0])

    def test_changed_primary_without_replica_piece(self):
        reads = self.readers()
        reads.submit(self.pieces[:1])
        self.stamps[10] = (10, 1, 64, 1, 1)
        with self.assertRaises(OSError):
            reads.wait()

    def test_primary_changes_during_retry(self):
        reads = self.readers()
        self.lib.data[11] = b""
        reads.submit(self.pieces)
        wait = self.lib.wait_for

        def change_on_retry(job):
            failed = wait(job)
            if job == 1:
                self.stamps[10] = (10, 1, 64, 1, 1)
            return failed

        self.lib.wait_for = change_on_retry
        with self.assertRaises(OSError):
            reads.wait()
        self.assertEqual(self.lib.waited, [0, 1])

    def test_primary_failure_still_drains_later_jobs(self):
        reads = self.readers()
        self.lib.data[10] = b""
        reads.submit(self.pieces)
        reads.submit([])
        self.assertFalse(reads.drain())
        self.assertEqual(self.lib.waited, [0, 2, 1])
        self.assertFalse(reads.flying)

    def test_close_drains_before_releasing_handles(self):
        index = dict(pieces=[L.UNIT], levels={"1": [0]}, slot=L.UNIT, side_bytes=1, files=["10"])
        with patch.object(L, "library", return_value=self.lib), patch.object(OneSizeLoader, "_fill_side"), \
                patch.object(L.Loader, "_memory", side_effect=lambda n: torch.empty(n, dtype=torch.uint8)):
            model = OneSizeLoader(index, 0, "cpu", heads=1)
        model.reads.submit(self.pieces)
        model.running, model.trust, model.workers = True, True, (Mock(), Mock())
        model.plan, model.pending, model.free, model.stream, model.ahead = (Mock() for _ in range(5))
        self.close.side_effect = lambda fd: self.assertEqual(self.lib.waited, [0])
        with patch.object(torch.cuda, "current_stream"):
            model.close()
            model.close()
        self.assertCountEqual([c.args[0] for c in self.close.call_args_list], [10, 11, 12])


if __name__ == "__main__":
    unittest.main()
