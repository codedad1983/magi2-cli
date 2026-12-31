"""Tells the page while a clip runs what each step waits for: the SSD, copying from RAM to the card, or the card's own work. web/live.js shows it.
Only clocks that run anyway and events that the card has passed already: nothing here makes the card wait, and without a page nothing is measured."""
import logging
import time

log = logging.getLogger("MAGI-2 Home")
EVERY = 2.                                                           # seconds between two messages within a step
SLOW = .2                                                            # part of a step that the card may stand still before a sentence says why


class Lane:
    """What the loader's thread does, by its own clock: seconds until reads were done, and copies to the card."""
    def __init__(self):
        self.ssd, self.bytes, self.free_bytes, self.free_seconds = 0., 0, 0, 0.

    def copied(self, n, seconds, free):
        """free: the place on the card was empty when the copy began. Otherwise the seconds are partly the card's work, and only the bytes count."""
        self.bytes += n
        if free:
            self.free_bytes, self.free_seconds = self.free_bytes + n, self.free_seconds + seconds

    def now(self):
        """(seconds for the SSD, bytes copied) up to here."""
        return self.ssd, self.bytes

    def copying(self, n):
        """Seconds that copying n bytes takes, by the copies that had the way for themselves."""
        return n * self.free_seconds / self.free_bytes if self.free_bytes else 0.


def share(seconds, waited, ssd, copying):
    """Divides a step: (waiting for the SSD, waiting for copies, the card's work). waited: how long the card stood still. ssd, copying: what the loader spent meanwhile."""
    seconds = max(0., seconds)
    waited = min(max(0., waited), seconds)
    copies = waited * copying / (ssd + copying) if ssd + copying > 0 else 0.
    return waited - copies, copies, seconds - waited


def slow(parts, more_ram=False, first=False):
    """What holds up the others, or None. more_ram: ram_gb was set by hand and the PC has more. first: the step that also fills the RAM."""
    ssd, copies, card = parts
    if ssd + copies < SLOW * (ssd + copies + card) or ssd + copies <= 0:
        return None
    return "copy" if copies > ssd else "first" if first else "ram_gb" if more_ram else "ssd"


def memory(device):
    """([GB used, GB in all] of the card, the same of the RAM), all programs together."""
    import psutil
    import torch
    from . import loader
    free, total = torch.cuda.mem_get_info(device)
    ram, box = psutil.virtual_memory(), loader.container_ram()
    used, whole = ram.total - ram.available, ram.total
    if box is not None and box[0] < whole:
        used, whole = box[1] - box[2], box[0]
    return [(total - free) / 1e9, total / 1e9], [used / 1e9, whole / 1e9]


class Live:
    """One group of clips. begin() before a step, layer() after each layer, step() after a step. A fault here never costs a clip."""
    def __init__(self, c, loader, waited, steps, which=lambda: "", passes=False, clock=time.monotonic):
        self.c, self.loader, self.waited, self.steps, self.which, self.passes, self.clock = c, loader, waited, steps, which, passes, clock
        self.server = self.node = None
        try:
            from server import PromptServer
            if PromptServer.instance.client_id:                      # never to other clients
                self.server, self.node = PromptServer.instance, str(PromptServer.instance.last_node_id)
        except Exception as e:
            self._off(e)
        self.begin()

    def _off(self, e):
        self.server = None
        log.debug("The page does not show what the steps wait for: %r", e)

    def begin(self):
        if self.server is None:
            return
        try:
            self.start = self.said = self.clock()
            self.before = self.waited(), *self.loader.lane.now()
        except Exception as e:
            self._off(e)

    def layer(self, i, n, layers):
        """i: the step, from 0. n: its layers that are under way."""
        if self.server is not None and self.clock() - self.said >= EVERY and n < layers:
            self._tell(i, n / layers)

    def step(self, i):
        if self.server is not None:
            self._tell(i, 1)
            self.begin()

    def _tell(self, i, part):
        try:
            c, lane, self.said = self.c, self.loader.lane, self.clock()
            waited, (ssd, copied) = self.waited(), lane.now()
            parts = share(self.said - self.start, waited - self.before[0], ssd - self.before[1], lane.copying(copied - self.before[2]))
            card, ram = memory(c.device)
            reading = c.reading
            first = i == 0 and len(reading) > 1 and reading[0] > 1.15 * reading[1]
            why = slow(parts, not c.asked["auto_ram"] and ram[1] - ram[0] > 8, first)
            self.server.send_sync("magi2_home_live", dict(node=self.node, step=i + 1, steps=max(self.steps, i + 1), passes=self.passes, clips=self.which().rstrip(": "), part=round(part, 3),
                                                         seconds=[round(x, 2) for x in parts], slow=why, card_gb=[round(x, 1) for x in card], ram_gb=[round(x, 1) for x in ram]), self.server.client_id)
        except Exception as e:
            self._off(e)
