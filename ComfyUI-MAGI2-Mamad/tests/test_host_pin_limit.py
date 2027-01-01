"""The system refuses to let the card read a block of RAM directly: ComfyUI gives back its part, or the clip goes on with less. Tiny blocks and made-up status codes, no card needed."""
import sys
import threading
import weakref
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch, Mock

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine import loader as L, session


class CacheLimits(TestCase):
    def simulate(self, codes, automatic=True, comfyui=None):
        self.calls = []
        self.freed, self.cleared = [], []
        self.reader = SimpleNamespace(memory=[], device="cuda", ram_gb=5 * L.UNIT / 1e9)
        self.reader._memory = lambda size, locked=False: L.Loader._memory(self.reader, size, locked)
        alloc = L.pages
        codes = iter(codes)

        def pages(n, huge):
            if self.calls:
                self.assertIsNone(self.calls[-1][1](), "previous buffer is still held by the retry")
            area = alloc(n, huge)
            self.calls.append((n, weakref.ref(area)))
            return area

        runtime = SimpleNamespace(cudaHostRegister=lambda *_: next(codes), cudaHostUnregister=self.freed.append)
        with (patch.object(L, "pages", pages), patch.object(L, "unused_ram", return_value=0),
              patch.object(L, "gpu_numa_node", return_value=None), patch.object(torch.cuda, "init"),
              patch.object(torch.cuda, "cudart", return_value=runtime), patch.object(torch.cuda, "synchronize"), patch.object(L, "_forget_error", self.cleared.append),
              patch.dict(sys.modules, {} if comfyui is None else {"comfy.model_management": comfyui})):
            try:
                result = L.Loader._cache(self.reader, 5 * L.UNIT, automatic)
                return None if result is None else len(result)
            finally:
                for block in self.reader.memory:
                    block.close()

    def test_exact(self):
        self.assertEqual(self.simulate([0]), 5 * L.UNIT)
        self.assertEqual(len(self.freed), 1)

    def test_aligned_half_and_release(self):
        self.assertEqual(self.simulate([2,0]), 2 * L.UNIT)
        self.assertEqual([x[0] for x in self.calls], [5 * L.UNIT, 2 * L.UNIT])
        self.assertEqual(len(self.freed), 1)
        self.assertEqual(self.reader.ram_gb, 2 * L.UNIT / 1e9)

    def test_no_optional_cache(self):
        self.assertIsNone(self.simulate([2,2]))
        self.assertEqual(self.reader.ram_gb, 0)
        self.assertEqual((len(self.calls), len(self.freed)), (2,0))

    def test_manual(self):
        with self.assertRaises(L.HostPinLimit):
            self.simulate([2], False)
        self.assertEqual(len(self.calls), 1)

    def test_the_kept_error_goes(self):
        """PyTorch has no cudaGetLastError. What ComfyUI does is used where it is there, and nothing that happens meanwhile stops the clip."""
        did = []
        with patch.dict(sys.modules, {"comfy.model_management": SimpleNamespace(discard_cuda_async_error=lambda: did.append("ComfyUI"))}):
            L._forget_error("cuda")
        with patch.dict(sys.modules, {"comfy.model_management": SimpleNamespace()}), patch.object(torch, "ones", side_effect=RuntimeError("the kept error")) as tiny:
            L._forget_error("cuda")
        self.assertEqual((did, tiny.call_count), (["ComfyUI"], 1))
        self.assertEqual(self.simulate([2, 2]), None)
        self.assertEqual(self.cleared, ["cuda", "cuda"])

    def test_an_operating_system_that_says_no(self):
        self.assertEqual(self.simulate([304, 0]), 2 * L.UNIT)

    def test_other_status(self):
        with self.assertRaisesRegex(MemoryError, "cudaHostRegister: 700") as error:
            self.simulate([700])
        self.assertNotIsInstance(error.exception, L.HostPinLimit)
        self.assertEqual(len(self.calls), 1)

    @staticmethod
    def comfyui(gives=True):
        """ComfyUI, whose text encoder holds 41 GB."""
        mm = SimpleNamespace(TOTAL_PINNED_MEMORY=41e9, asked=[])
        def free_registrations(size, evict_active=True):
            mm.asked.append(size)
            mm.TOTAL_PINNED_MEMORY -= size if gives else 0
        mm.free_registrations = free_registrations
        return mm

    def test_comfyui_gives_its_part_back(self):
        mm = self.comfyui()
        self.assertEqual(self.simulate([2, 0], comfyui=mm), 5 * L.UNIT)              # all of it, with the same block
        self.assertEqual((mm.asked, len(self.calls), len(self.cleared)), ([5 * L.UNIT], 1, 1))
        self.assertEqual(self.simulate([2, 2, 2, 0], comfyui=self.comfyui()), 2 * L.UNIT)
        self.assertEqual(self.simulate([2, 0], comfyui=self.comfyui(False)), 2 * L.UNIT)                # it has nothing to give: half at once
        self.assertEqual(self.simulate([2, 0], comfyui=SimpleNamespace(TOTAL_PINNED_MEMORY=41e9)), 2 * L.UNIT)              # an older ComfyUI

    def test_nothing_is_taken_from_the_text_encoder(self):
        mm, seen = self.comfyui(), []
        def beside():
            L.beside_text.now = True
            try:
                self.simulate([2], False, mm)
            except L.HostPinLimit as e:
                seen.append(e)
        thread = threading.Thread(target=beside)
        thread.start()
        thread.join()
        self.assertEqual((len(seen), mm.asked), (1, []))

    def test_what_the_message_says(self):
        for windows in (True, False):
            with patch.object(L, "WINDOWS", windows), self.assertRaises(L.HostPinLimit) as error:
                self.simulate([2], False)
            self.assertIn("Lower 'ram_gb' in 'Load Model'", str(error.exception))
            self.assertNotRegex(str(error.exception), r"(?i)\bCUDA error\b|\b(cuda|hip)Error\w+|out of memory")                # there ComfyUI's page says to update the driver
            self.assertEqual("half of the RAM" in str(error.exception), windows)

    def test_non_registration_failure(self):
        m = SimpleNamespace(_memory=Mock(side_effect=MemoryError("pages")))
        with self.assertRaisesRegex(MemoryError, "pages"):
            L.Loader._cache(m, 5 * L.UNIT, True)
        m._memory.assert_called_once()

    @staticmethod
    def context():
        return SimpleNamespace(index={}, device="cuda", away=[], stay=30.2, ram_gb=45.2,
                               ring=10., key=("a", "b", 45.2, "c"), notes=[],
                               plan=SimpleNamespace(stay_gb=30.2, ram_gb=48.2))

    def test_session_and_plan(self):
        c = self.context()
        s = session.Session()
        reader = Mock(return_value=SimpleNamespace(ram_gb=15.1, host_bytes=30.1e9, close=lambda: None))
        self.addCleanup(session.S.refused, float("inf"))
        with patch.object(session, "Loader", reader), patch.object(session, "_reserving", return_value=""), self.assertLogs(session.log, "WARNING"):
            s._open(c=c)
            self.assertIs(s._open(c=c), s.loader)
            reader.assert_called_once_with(c.index, 30.2, c.device, ring_gb=10., shrink_cache=True)
            self.assertEqual(c.stay, c.plan.stay_gb)
            self.assertAlmostEqual(c.plan.ram_gb, 33.1)
            self.assertAlmostEqual(c.ram_gb, 30.1)
            self.assertEqual(c.key, s.key)
            self.assertEqual(c.key[2], c.ram_gb)
            self.assertEqual(len(c.notes),1)
            # The mocked PC can pin 48 GB. Real Windows test hosts may allow much less.
            with patch.object(session.S.system, "lockable_gb", return_value=48.):
                self.assertAlmostEqual(session.S.lockable_gb(), 30.1)         # limit the next automatic plan
                self.assertEqual(session.S.lockable_gb(.5), 48.)              # preserve the system limit
            with patch.object(session.S.system, "lockable_gb", return_value=16.):
                self.assertEqual(session.S.lockable_gb(), 16.)                # a smaller system limit wins
                self.assertEqual(session.S.lockable_gb(.5), 16.)
            s.close()

    def test_every_kind_of_weights_and_several_clips(self):
        self.addCleanup(session.S.refused, float("inf"))
        for index, name in (({}, "Loader"), ({"slot": 1}, "OneSizeLoader"), ({"slot": 1, "entropack": 1}, "entropack.Loader"), ({"slot": 1, "latentflow": 1}, "latentflow.Loader")):
            for together in (False, True):
                c, s = self.context(), session.Session()
                c.index = index
                if together:                                                  # engine/together.py: no notes and no plan of its own
                    del c.notes, c.plan
                where = "engine." + name if "." in name else "engine.session." + name
                with patch(where, Mock(return_value=SimpleNamespace(ram_gb=15.1, host_bytes=30.1e9, close=lambda: None))) as reader, patch.object(session, "_reserving", return_value=""), self.assertLogs(session.log, "WARNING"):
                    s._open(c=c)
                self.assertTrue(reader.call_args.kwargs["shrink_cache"], name)
                self.assertEqual((c.stay, round(c.key[2], 1)), (15.1, 30.1))
                s.close()

    def test_a_limit_as_windows_has_it(self):
        """All that is held counts together. Every kind of weights gets the largest share that fits, and everything goes back."""
        from engine import entropack, latentflow, one_size
        index = dict(pieces=[L.UNIT // 256], levels={"1": [0]}, side_bytes=64, files=[], slot=L.UNIT)
        for reader in (L.Loader, one_size.OneSizeLoader, entropack.Loader, latentflow.Loader):
            for shares, got in ((9, 8), (5, 4), (2, 0), (-1e9, 0)):               # UNITs that Windows allows beside the tables and the ring, and those that the experts get of 8. Last: it allows nothing at all
                held, ring = {}, L.HOST_SLOTS * L.slot_size(index) + 2 * L.PAGE
                def register(address, size, _):
                    if sum(held.values()) + size > ring + shares * L.UNIT:
                        return 2
                    held[address] = size
                    return 0
                runtime = SimpleNamespace(cudaHostRegister=register, cudaHostUnregister=held.pop)
                with (patch.object(L, "unused_ram", return_value=0), patch.object(L, "gpu_numa_node", return_value=None), patch.object(torch.cuda, "init"), patch.object(torch.cuda, "device"),
                      patch.object(torch.cuda, "cudart", return_value=runtime), patch.object(torch.cuda, "synchronize"), patch.object(L, "_forget_error"), patch.object(reader, "_fill_side", lambda self: None)):
                    loader = reader(index, 8 * L.UNIT / 1e9, "cuda", threads=2, heads=2, shrink_cache=True)
                    self.assertEqual((round(loader.ram_gb * 1e9 / L.UNIT), 0 if loader.arena is None else len(loader.arena) // L.UNIT), (got, got), reader)
                    self.assertEqual((loader.ring.size, all(m.plain for m in loader.memory)), (L.HOST_SLOTS * L.slot_size(index), shares < 0), reader)
                    loader.close()
                self.assertEqual(held, {})

    def test_a_block_that_only_passes_through(self):
        """What loads the trunk or the text encoder goes through ordinary RAM when the system refuses it, and brings the same bytes. Beside the text encoder there is an error, because there is a second try."""
        from engine.files import SafeFile
        import safetensors.torch, tempfile
        refused = SimpleNamespace(cudaHostRegister=lambda *_: 2, cudaHostUnregister=self.fail)
        with (tempfile.TemporaryDirectory() as folder, patch.object(L, "gpu_numa_node", return_value=None), patch.object(torch.cuda, "init"), patch.object(torch.cuda, "cudart", return_value=refused),
              patch.object(torch.cuda, "synchronize") as waits, patch.object(L, "_forget_error")):
            path = str(Path(folder) / "small.safetensors")
            want = {f"layer.{i}": torch.randint(-128, 128, (7, 9001 + i), dtype=torch.int8) for i in range(5)}
            safetensors.torch.save_file(want, path)
            for block in (1 << 16, 1 << 20):
                got = {key: torch.zeros(value.numel(), dtype=torch.uint8) for key, value in want.items()}
                with self.assertLogs("MAGI-2 Home", "INFO") as lines:
                    SafeFile(path).load("cuda", block=block, part=1 << 14, keys=list(want), place=got.get)
                self.assertTrue(all(torch.equal(got[key].view(torch.int8).view(value.shape), value) for key, value in want.items()))
                self.assertIn("ordinary RAM", lines.output[0])
            self.assertEqual(waits.call_count, 2)                             # the card may still read when a block goes
            with self.assertRaises(L.HostPinLimit):
                L.Memory(L.PAGE, "cuda", locked=True)
            L.beside_text.now = True
            try:
                with self.assertRaises(L.HostPinLimit):
                    L.Memory(L.PAGE, "cuda")
            finally:
                L.beside_text.now = False

    def test_small_tensors(self):
        """PyTorch's own locked RAM comes from the same limit, which ComfyUI's models may have used up. Without it, a copy to the card waits, because nobody else keeps the tensor."""
        real, x, how = torch.empty, torch.arange(5), []
        def empty(*shape, pin_memory=False, **more):
            if pin_memory:
                raise RuntimeError("no more of it")
            return real(*shape, **more)
        with patch.object(torch, "empty", empty):
            made = L.locked((3, 2), torch.int32)
        self.assertEqual((made.shape, made.dtype), ((3, 2), torch.int32))
        to = torch.Tensor.to
        for there, waits in ((lambda t: t.clone(), False), (Mock(side_effect=RuntimeError("no more of it")), True)):
            with patch.object(torch.Tensor, "pin_memory", there, create=True), patch.object(torch.Tensor, "to", lambda t, *a, non_blocking=False: how.append(not non_blocking) or to(t, *a)):
                self.assertTrue(torch.equal(L.send(x, "cpu"), x))
            self.assertEqual(how.pop(), waits)

    def test_mandatory_blocks(self):
        c, s = self.context(), session.Session()
        with patch.object(session, "Loader", side_effect=L.HostPinLimit("mandatory")) as reader, patch.object(session, "_reserving", return_value=""):
            with self.assertRaisesRegex(MemoryError, "mandatory"):
                s._open(c=c)
        self.assertEqual((reader.call_count, c.stay, s.loader), (1, 30.2, None))

    def test_beside_the_text(self):
        """Refused while the text is encoded, there afterwards: nothing gets smaller, and nothing stops."""
        c, s = self.context(), session.Session()
        c.budget, c.least, c.card_gb = [1.], [1.], 0.
        s.setup, whole = c, SimpleNamespace(ram_gb=30.2, host_bytes=45.2e9, close=lambda: None)
        with (patch.object(session, "Loader", side_effect=[L.HostPinLimit("refused. Lower it"), whole]) as reader, patch.object(session, "_reserving", return_value=""),
              patch.object(torch.cuda, "device"), self.assertLogs(session.log, "INFO") as lines):
            s._start()
            s._opened()
            self.assertIsNone(s.loader)
            self.assertIs(s._open(), whole)
        self.assertEqual([call.kwargs.get("shrink_cache") for call in reader.call_args_list], [None, True])
        self.assertEqual((c.stay, c.notes, len(lines.output)), (30.2, [], 1))
        s.close()

    def test_the_next_clip_keeps_the_smaller_block(self):
        self.addCleanup(session.S.refused, float("inf"))
        c, s = self.context(), session.Session()
        with patch.object(session, "Loader", Mock(return_value=SimpleNamespace(ram_gb=15.1, host_bytes=30.1e9, close=lambda: None))), patch.object(session, "_reserving", return_value=""), self.assertLogs(session.log, "WARNING"):
            s._open(c=c)
        self.assertEqual(45.2 - s._refused(45.2, []), s.key[2])
        self.assertEqual((s._refused(45.2, [39]), s._refused(16., [])), (0., 0.))
        s.close()
        self.assertEqual(s._refused(45.2, []), 0.)


if __name__ == "__main__":
    main()
