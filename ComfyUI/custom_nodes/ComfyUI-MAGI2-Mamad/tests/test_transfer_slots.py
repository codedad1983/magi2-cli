"""Piece transfer slots follow actual token counts. No GPU or tensor storage needed."""
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine import parts


def test_transfer_slot_sizes():
    pool = parts.Parts(262144, waiting=2048, device="cpu")
    done = SimpleNamespace(query=lambda: True)
    stream = SimpleNamespace(record_event=lambda: done)
    slots = pool._slots

    def empty(shape, *, dtype, device):
        assert dtype == torch.bfloat16 and shape[1] == parts.STREAMS * parts.WIDTH
        return SimpleNamespace(shape=shape)

    with (patch.object(torch, "empty", empty),
          patch.object(torch.cuda, "current_stream", return_value=stream),
          patch.object(pool, "_can_alloc_second_slot", return_value=False) as approve):
        # The configured piece limit can be much larger than the entire clip.
        assert pool._pick_free_slot(2048) == 0
        assert slots[0].shape[0] == 2048
        approve.assert_not_called()
        pool._slot_state[0] = "in_use"
        assert pool._pick_free_slot(127) is None
        approve.assert_called_once_with(127 * parts.ROW)
        assert len(slots) == 1

        approve.return_value = True
        assert pool._pick_free_slot(127) == 1
        approve.assert_called_with(127 * parts.ROW)
        assert slots[1].shape[0] == 127

        # Grow a free slot, then reuse it for a narrower tail without reallocating.
        assert pool._pick_free_slot(512) == 1
        grown = slots[1]
        assert grown.shape[0] == 512
        assert pool._pick_free_slot(79) == 1 and slots[1] is grown

        # A previous copy is still reading the old buffer when a larger piece arrives.
        pending = SimpleNamespace(query=lambda: False)
        pool._slot_d2h_ev[1], pool._slot_d2h_busy[1] = pending, True
        assert pool._pick_free_slot(1024) == 1
        assert slots[1].shape[0] == 1024
        assert pool._d2h_pending[0][0] is grown and pool._d2h_pending[0][1] is pending


if __name__ == "__main__":
    test_transfer_slot_sizes()
