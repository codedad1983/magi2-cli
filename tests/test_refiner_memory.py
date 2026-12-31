"""The refiner's pageable retry after CUDA rejects host registration. No GPU needed."""
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch
from weakref import ref

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine import loader, refiner


class RoomTests(TestCase):
    def test_pageable_retry_releases_unregistered_buffer(self):
        allocate_pages, allocate_tensor = loader.pages, torch.empty
        failed_page = None

        def pages(size, huge):
            nonlocal failed_page
            area = allocate_pages(size, huge)
            failed_page = ref(area)
            return area

        def pageable(shape, *, dtype):
            self.assertIsNotNone(failed_page)
            if failed_page() is not None:
                raise MemoryError("The retry exceeds the one-buffer budget")
            return allocate_tensor(shape, dtype=dtype)

        cudart = SimpleNamespace(cudaHostRegister=lambda *args: 2)
        room = refiner.Room("cuda")
        with (patch.object(loader, "pages", pages),
              patch.object(loader, "unused_ram", return_value=0),
              patch.object(torch.cuda, "init"),
              patch.object(torch.cuda, "cudart", return_value=cudart),
              patch.object(torch, "empty", pageable),
              self.assertLogs(refiner.log, "INFO") as logs):
            tensor = room.empty((1, 1, 1, 4), torch.float32, "cpu")

        self.assertEqual(tensor.shape, (1, 1, 1, 4))
        self.assertEqual(tensor.dtype, torch.float32)
        self.assertEqual(tensor.device.type, "cpu")
        self.assertEqual(room.held, [])
        self.assertIn("RAM directly", logs.output[0])


if __name__ == "__main__":
    main()
