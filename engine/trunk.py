"""The part of the trunk that does not fit on the card: these layers wait in locked RAM, and each goes to the card just before its turn.

Trunk holds the layers in RAM and stays for the next clip. Shuttle brings them, one ahead, through a small room on the card. The copies run
beside the card's work on a stream of their own, so they cost next to nothing as long as a layer takes longer than its copy."""
import torch

from .files import TYPES
from .layout import LAYERS


def layer_keys(file):
    """Names of the tensors of every layer, and of those outside the layers."""
    layers, rest = [[] for _ in range(LAYERS)], []
    for key in file.at:
        if key.startswith("block.layers."):
            layers[int(key.split(".")[2])].append(key)
        else:
            rest.append(key)
    return layers, rest


def layer_sizes(file):
    return [sum(-(-file.at[key][3] // 256) * 256 for key in keys) for keys in layer_keys(file)[0]]


def room_size(sizes, away):
    """Bytes on the card for the layers that come and go: the largest one, or two of the others."""
    waiting = sorted((sizes[i] for i in away), reverse=True)
    return max(waiting[0], waiting[-1] * min(2, len(waiting))) if waiting else 0


class Trunk:
    """The layers in `away`, in locked RAM."""
    def __init__(self, file, away, device, check=lambda: None):
        from .loader import Memory
        keys, self.away, self.tables, at = layer_keys(file)[0], sorted(away), {}, 0
        for i in self.away:
            start, table = at, []
            for key in keys[i]:
                dtype, shape, _, size = file.at[key]
                table.append((key, dtype, shape, at - start, size))
                at += -(-size // 256) * 256
            self.tables[i] = start, at - start, table
        self.size, self.memory = at, Memory(at, device)
        try:
            places = {key: self.memory.data[start + p:start + p + size] for start, _, table in self.tables.values() for key, _, _, p, size in table}
            file.load(device, check, keys=places, place=places.get)
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.memory is not None:
            self.memory.close()
        self.memory = None


class _Views:
    """The tensors of one layer inside the room, for model.Layer."""
    def __init__(self, block, table):
        self.at = {key: (dtype, shape, p, size) for key, dtype, shape, p, size in table}
        self.block = block

    def tensor(self, key):
        dtype, shape, p, size = self.at[key]
        return self.block[p:p + size].view(TYPES[dtype]).view(shape)


class Shuttle:
    """get(i) gives the tensors of layer i on the card, done(i) says that the work with them has been handed to the card."""
    def __init__(self, trunk, sizes, device):
        self.trunk, self.device, self.order = trunk, device, trunk.away
        self.room = torch.empty(room_size(sizes, trunk.away), dtype=torch.uint8, device=device)
        self.stream, self.next, self.held, self.ended = torch.cuda.Stream(device), 0, {}, []         # held: layer -> (start, end, event of its copy)

    def _fetch(self, i):
        """Starts the copy of layer i. False if its place is still in use."""
        if i in self.held:
            return True
        start, size, _ = self.trunk.tables[i]
        at = self.next if self.next + size <= len(self.room) else 0
        if any(a < at + size and at < b for a, b, _ in self.held.values()):
            return False
        with torch.cuda.stream(self.stream):
            for a, b, event in self.ended:                                      # the card may still work with what was there
                if a < at + size and at < b:
                    self.stream.wait_event(event)
            self.room[at:at + size].copy_(self.trunk.memory.data[start:start + size], non_blocking=True)
            self.room.record_stream(self.stream)                                # when a clip is stopped, this memory waits for the copy
            self.held[i] = at, at + size, self.stream.record_event()
        self.ended = [e for e in self.ended if not (at <= e[0] and e[1] <= at + size)]
        self.next = at + size
        return True

    def _after(self, i):
        return self.order[(self.order.index(i) + 1) % len(self.order)]

    def get(self, i):
        if not self._fetch(i):
            self.held.clear()                                                   # cannot happen while layers come in order
            raise RuntimeError(f"no room for layer {i} on the card")
        a, b, event = self.held[i]
        torch.cuda.current_stream(self.device).wait_event(event)
        if len(self.order) > 1:
            self._fetch(self._after(i))
        return _Views(self.room[a:b], self.trunk.tables[i][2])

    def done(self, i):
        a, b, _ = self.held.pop(i)
        self.ended.append((a, b, torch.cuda.current_stream(self.device).record_event()))
        if len(self.order) > 1:
            self._fetch(self._after(i))
