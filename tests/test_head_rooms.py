"""CPU checks for expert cache room assignment. Run with python tests/test_head_rooms.py."""

import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine.loader import CARD_SLOTS, HEADS, UNIT, Loader, divide_rooms
from engine import settings

EXPERTS = 256
TWO_BIT_ROOMS = {"2.0": (384, 640)}


def make_loader(typical, ram_units, card_units=0):
    loader = Loader.__new__(Loader)
    loader.N = len(next(iter(typical.values())))
    loader.typical = typical
    loader.level_bits = torch.tensor([1., 2., 4.], device="cpu")
    loader.units_of = [1, 2, 2]
    loader.slot_bytes = 4 * EXPERTS * UNIT
    loader.card_start = CARD_SLOTS * loader.slot_bytes
    loader.card_bytes = card_units * UNIT
    loader.arena = range(ram_units * UNIT)  # Only the length matters for allocation.
    loader.regions, loader.shared_for, loader.margin = {}, None, None
    loader.running, loader.memory, loader.fds = False, [], []
    return loader


def keep(loader, head, region, need):
    """Loader._keep() with (expert, piece) instead of numbers."""
    asked = np.zeros(3 * EXPERTS, dtype=bool)
    asked[[256 * p + e for e, p in need]] = True
    return tuple([(q % 256, q // 256) for q in part.tolist()] for part in loader._keep(head, region, asked))


def pieces_for(*pieces):
    return [(e, p) for p in pieces for e in range(EXPERTS)]


def room_units(loader):
    return [loader.regions[k].units for k in range(loader.N)]


class HeadRoomTests(unittest.TestCase):
    def assert_retained(self, loader, head, need):
        region = loader.regions[head]
        self.assertEqual(keep(loader, head, region, need), (need, []), f"head {head}")
        self.assertEqual(keep(loader, head, region, need), ([], []), f"head {head}")

    def test_exact_two_bit_floor(self):
        loader = make_loader(TWO_BIT_ROOMS, ram_units=1024)
        loader.plan = SimpleNamespace(budget=[1., 2., 2.], lows=[0, 1, 1])
        loader._share_for()

        self.assertEqual(room_units(loader), [512, 512])
        for head in range(loader.N):
            self.assert_retained(loader, head, pieces_for(1))

    def test_short_budget_uses_whole_two_unit_pieces(self):
        sizes = divide_rooms([1024] * 4, 4, 4092)
        self.assertEqual(sum(sizes), 4092)
        self.assertEqual(sum(x // 2 for x in sizes), 2046)
        self.assertLessEqual(max(sizes) - min(sizes), 2)
        self.assertEqual(divide_rooms([512, 512], 2, 0), [0, 0])

    def test_fixed_card_heads_need_no_margin(self):
        loader = make_loader({"4.0": (768, 1024, 1106)}, ram_units=1024, card_units=2048)
        loader.slot_bytes = 1106 * UNIT
        loader.plan = SimpleNamespace(budget=[4.], lows=[2])
        loader._share_for()
        self.assertEqual(sum(r.on_card for r in loader.regions.values()), 2)
        self.assertEqual(room_units(loader), [1024] * 3)

    def test_fixed_floor_reserves_enough_for_whole_heads_when_io_limited(self):
        index = {"levels": {"1": [0], "2": [1], "4": [1, 2]}, "pieces": [UNIT, 2 * UNIT, 2 * UNIT]}
        head = 1024 * UNIT / 1e9
        for on_card in (0., 3.5):
            gb = settings.experts_gb(index, 1000, 7., bits=[1.58] * 16, least=4, on_card=on_card)
            remaining = (HEADS - int(on_card / head)) * head
            self.assertGreaterEqual(gb - 1., remaining - 1e-8)
            self.assertLessEqual(gb, remaining + 1.01)
        self.assertEqual(settings._useful_gb(((4., 4),) * 16, 1106, 7., 90., 0.), settings.LEAST_RAM)

    def test_one_bit_floor_keeps_the_uneven_distribution(self):
        loader = make_loader(TWO_BIT_ROOMS, ram_units=1024)
        loader.plan = SimpleNamespace(budget=[2., 2., 2.], lows=[0, 0, 0])
        loader._share_for()

        self.assertEqual(room_units(loader), [384, 640])
        need = pieces_for(1)
        self.assertEqual(loader.there_gb, 0.)
        self.assertEqual(keep(loader, 0, loader.regions[0], need), (need[:192], need[192:]))
        self.assert_retained(loader, 1, need)
        self.assertAlmostEqual(loader.there_gb, (384 + 512) * UNIT / 1e9)

    def test_floor_change_reassigns_rooms_at_the_same_budget(self):
        loader = make_loader(TWO_BIT_ROOMS, ram_units=1024)
        loader.plan = SimpleNamespace(budget=[2., 2., 2.])
        loader._share_for()
        first = loader.regions[0]
        self.assertEqual(first.units, 384)

        loader.plan.lows = [0, 1, 1]
        loader._share_for()
        second = loader.regions[0]
        self.assertIsNot(second, first)
        self.assertEqual(room_units(loader), [512, 512])

        loader._share_for()
        self.assertIs(loader.regions[0], second)

    def test_exact_four_bit_floor_saturates_all_heads(self):
        with (ROOT / "engine" / "rooms.json").open() as f:
            typical = json.load(f)
        loader = make_loader(typical, ram_units=HEADS * 1024)
        loader.plan = SimpleNamespace(budget=[1., 3.5, 3.5], lows=[0, 2, 2])
        loader._share_for()

        self.assertEqual(room_units(loader), [1024] * HEADS)
        need = pieces_for(1, 2)
        for head in range(HEADS):
            self.assert_retained(loader, head, need)

    def test_partial_extra_room_follows_head_demand(self):
        loader = make_loader({"3.0": (512, 1024)}, ram_units=1152)
        loader.plan = SimpleNamespace(budget=[3., 3., 3.], lows=[1, 1, 1])
        loader._share_for()

        # Both heads have the two-bit floor. They split the remaining 128 units one to three.
        self.assertEqual(room_units(loader), [544, 608])
        need = pieces_for(1) + [(e, 2) for e in range(64)]
        for head, kept in enumerate((272, 304)):
            self.assertEqual(keep(loader, head, loader.regions[head], need), (need[:kept], need[kept:]))

    def test_head_arena_and_card_bounds(self):
        for ram_units, expected in ((1001, [501, 500]), (2500, [1024, 1024])):
            with self.subTest(ram_units=ram_units):
                loader = make_loader({"3.5": (768, 1024) * 2}, ram_units, card_units=2048)
                loader.plan = SimpleNamespace(budget=[4., 4., 4.], lows=[2, 2, 2])
                loader._share_for()

                regions = [loader.regions[k] for k in range(loader.N)]
                card = [r for r in regions if r.on_card]
                ram = [r for r in regions if not r.on_card]
                self.assertEqual([r.units for r in card], [1024, 1024])
                self.assertEqual([r.units for r in ram], expected)
                for group, start, end in (
                    (card, loader.card_start, loader.card_start + loader.card_bytes),
                    (ram, 0, len(loader.arena)),
                ):
                    previous_end = start
                    for region in sorted(group, key=lambda r: r.start):
                        self.assertGreaterEqual(region.start, previous_end)
                        previous_end = region.start + region.units * UNIT
                        self.assertLessEqual(previous_end, end)


if __name__ == "__main__":
    unittest.main()
