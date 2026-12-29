"""One clip from the settings, and what stays in RAM until the next one.

prepare() runs before the text is encoded: it checks everything, then fetches a part of the first step in the background.
run() makes the clip."""
import gc
import logging
import threading
import time
import traceback
import weakref
from types import SimpleNamespace

import torch

from . import precision, settings as S
from .layout import FPS, LAYERS, token_count
from .loader import Loader, make_plan
from .model import Clip, Model
from .steps import sample, schedule
from .trunk import Trunk

log = logging.getLogger("MAGI-2 Home")
_holder = lambda: None                              # weak: the session that holds RAM now. Two shares would not fit.


class Session:
    """Belongs to the node. ComfyUI drops the node when another workflow runs or when the user frees the memory; the RAM goes with it."""

    def __init__(self):
        self.loader, self.trunk, self.key, self.setup, self.thread, self.failed, self.warming = None, None, None, None, None, None, False

    def close(self):
        self._join()
        if self.loader is not None:
            self.loader.close()
        if self.trunk is not None:
            self.trunk.close()
        self.loader = self.trunk = self.key = self.setup = None

    def _join(self, check=lambda: None):
        """Ends the reading ahead after the head it is at. Everything that it brought stays. `check` may raise to stop the run."""
        self.warming = False
        if self.thread is not None:
            while self.thread.is_alive():
                self.thread.join(.2)
                check()
            self.thread = None

    # ---- before the text is encoded

    def prepare(self, experts, trunk, width, height, seconds, ram_gb, card_gb=None, ssd_gb_s=None, bits=None, quality="balanced", trunk_layers=None, fps=FPS, levels=None, device=None,
                say=lambda text: None, ahead=True):
        """Checks the files, the memory and the SSD, and chooses what is on auto. The prompt has no part in it: a seed and settings
        give the same clip whatever ran before. With `ahead`, a thread then reserves the RAM and starts to read."""
        global _holder
        self._join()
        levels = levels or schedule()
        wish = str(experts), str(trunk), width, height, seconds, ram_gb, card_gb, ssd_gb_s, bits, quality, trunk_layers, fps, levels, str(device)
        steps = len(levels[0]) - 1
        S.check_card(device)
        index, file = S.check_experts(experts), S.check_trunk(trunk)
        if width % 16 or height % 16:
            raise S.SetupError(f"Width and height must be multiples of 16, not {width} x {height}.")
        other = _holder()
        if other is not None and other is not self:
            other.close()
        gc.collect()
        torch.cuda.empty_cache()
        size = token_count(width, height, seconds, S.TEXT, fps)
        try:
            card, away = S.choose_card(card_gb, size + 1000, file, index, device, 0., trunk_layers, list(self.key[-1]) if self.key else None)
        except S.CardFull as e:
            fits = max((i / 2 for i in range(2, int(2 * seconds) + 1) if token_count(width, height, i / 2, S.TEXT, fps) + 1000 <= e.tokens - 100), default=0)
            raise S.SetupError(f"{e} At {width} x {height}, " + (f"up to {fits:g} s should fit now." if fits else "not even 1 s fits now.")) from None
        away_gb, asked, held = sum(S.layer_sizes(file)[i] for i in away) / 1e9, ram_gb, 0.
        if ram_gb is None:                                                         # auto: once chosen it stays, while the PC has room left
            held = ((self.loader.host_bytes if self.loader else 0) + (self.trunk.size if self.trunk else 0)) / 1e9
            pictures = fps * seconds * width * height * 12 / 1e9
            ram_gb = self.key[2] if held and self.key[-1] == tuple(away) and S.free_ram_gb() > S.leave_gb(pictures) - 2 else S.auto_ram(index, held, pictures)
        key = str(experts), str(trunk), ram_gb, ssd_gb_s, str(device), index["id"], tuple(away)
        if self.key != key:                                                        # also when a clip needs another number of layers in RAM
            self.close()
        if self.loader is None:
            S.check_ram(ram_gb, index, away_gb, asked is None)
        if ssd_gb_s is None:
            say("Testing the SSD")
        disk = ssd_gb_s or S.disk_speed(index)
        stay, ring = S.split_ram(ram_gb, disk, index, away_gb)
        slow = S.slower(device)
        budget = list(bits or S.choose_bits(size, disk, stay + card, quality, slow, levels[0]))
        budget = [min(b, max(float(n) for n in index["levels"])) for b in budget]           # 2 bits at most without the "plus 2 bits" file
        work = [slow * S.gpu_seconds(size)] * steps
        total = sum(max(w, r) for w, r in zip(work, precision.seconds(budget, stay + card, disk, 0)))
        chosen = precision.text(budget)
        if "4" not in index["levels"]:
            log.info("magi2_experts_2bit_to_4bit.safetensors is not there: no expert gets more than 2 bits. We judged clips only with all three files.")
        log.info("%d tokens, SSD %.1f GB/s, %.1f GB of experts in RAM (and %.1f GB on their way) and %.1f GB on the card. Bits per weight in the steps: %s. "
                 "About %.0f s for the %d steps, %.0f s of it waiting for the SSD.",
                 size, disk, stay, ring, card, chosen, total, steps, total - sum(work))
        if away:
            log.info("The card is too small for the whole trunk: %d of its %d layers, %.1f GB, wait in RAM and come to the card in every step.", len(away), LAYERS, away_gb)
        if total > 1.5 * sum(work) and disk < 3.4:                                # a good SSD that is merely slower than the card is no reason to warn
            time_ = lambda s: f"{s / 60:.0f} minutes" if s > 90 else f"{s:.0f} seconds"
            slow_ssd = (f"The SSD with the experts reads only {disk:.2g} GB/s, so the {steps} steps take about {time_(total)} instead of {time_(sum(work))}: "
                        "move the experts' files to a faster NVMe SSD, or give the node more RAM.")
            log.warning(slow_ssd)
            say(slow_ssd)
        self.setup = SimpleNamespace(wish=wish, file=file, index=index, key=key, device=device, ram_gb=ram_gb, stay=stay, ring=ring, card_gb=card,
                                     auto=card_gb is None and trunk_layers is None, away=away, away_gb=away_gb, tokens=size + 1000,
                                     budget=budget, chosen=chosen, disk=disk, levels=levels, fps=fps)
        _holder = weakref.ref(self)
        if ahead:
            self.warming, self.failed = True, None
            self.thread = threading.Thread(target=_ahead, args=(weakref.ref(self),), daemon=True, name="MAGI-2 ahead")
            self.thread.start()
        return self.setup

    def _open(self, say=lambda text: None):
        """The loader with its RAM share, the same one as long as the settings did not change."""
        c = self.setup
        if self.loader is None:
            say(f"Reserving {S.host_gb(c.ram_gb, c.index, c.away_gb):.0f} GB of RAM")
            if c.away and self.trunk is None:
                self.trunk = Trunk(c.file, c.away, c.device)
            try:
                self.loader, self.key = Loader(c.index, c.stay, c.device, ring_gb=c.ring), c.key
            except BaseException:
                if self.trunk is not None:
                    self.trunk.close()
                    self.trunk = None
                raise
        return self.loader

    # ---- the clip

    def run(self, text, experts, trunk, width, height, seconds, seed, ram_gb, card_gb=None, ssd_gb_s=None, bits=None, quality="balanced", trunk_layers=None,
            fps=FPS, levels=None, first=None, noise=None, device=None, say=lambda text: None, check=lambda: None, progress=lambda done, total, clean: None):
        """Video and sound latents on the CPU. ram_gb, card_gb, ssd_gb_s and bits: None chooses them. levels: from
        steps.schedule(), None is the model's own. first: a first picture, the normalised Wan 2.2 latent [48, 1, h, w].
        noise: video [48, T, h, w] and sound [A, 64] to start from, None makes them from the seed. `check` may raise to stop the run."""
        if text.ndim != 2 or text.shape[1] != 5120 or not len(text):
            raise S.SetupError("The text input is not a MAGI-2 text embedding. Connect 'MAGI-2 Home Text Encode'.")
        if first is not None and tuple(first.shape) != (48, 1, height // 16, width // 16):
            size = f"{first.shape[-1] * 16} x {first.shape[-2] * 16}" if first.ndim == 4 and tuple(first.shape[:2]) == (48, 1) else f"a latent of shape {tuple(first.shape)}"
            raise S.SetupError(f"The first frame is {size}, but the clip is {width} x {height}. Both must have the same size.")
        levels = levels or schedule()
        self._join(check)
        if self.failed:
            failed, self.failed, self.setup = self.failed, None, None
            raise failed
        if self.setup is None or self.setup.wish != (str(experts), str(trunk), width, height, seconds, ram_gb, card_gb, ssd_gb_s, bits, quality, trunk_layers, fps, levels, str(device)):
            self.prepare(experts, trunk, width, height, seconds, ram_gb, card_gb, ssd_gb_s, bits, quality, trunk_layers, fps, levels, device, say, ahead=False)
        c = self.setup
        with torch.inference_mode(False), torch.no_grad(), torch.cuda.device(device):    # the loader's threads must write into these tensors
            text = text.detach().float().clone()
            first = None if first is None else first.detach().to(device, torch.float32, copy=True)
            tries = 0
            while True:
                self.step = 0
                try:
                    with S.CardLimit(device):
                        return self._clip(c, text, first, (width, height, seconds, seed, fps, noise), say, check, progress)
                except torch.cuda.OutOfMemoryError as e:
                    traceback.clear_frames(e.__traceback__)                              # they hold the model
                    if not c.auto or self.step > 1 or tries == 3:
                        raise S.SetupError(f"The card ran out of memory in step {self.step + 1}. "
                                           + ("Choose a smaller or shorter clip." if c.auto else "Set trunk_layers to -1, or lower it.")) from None
                    tries += 1
                except BaseException as e:
                    traceback.clear_frames(e.__traceback__)
                    raise
                finally:
                    self.setup = None                                                    # the next clip looks at the PC again
                    if self.loader is not None:
                        self.loader.stop()
                    gc.collect()
                    torch.cuda.empty_cache()
                say("The card is fuller than expected: trying again with a smaller share for the experts")
                card, away = S.choose_card(None, c.tokens, c.file, c.index, device, 2.5 * tries)
                if away != c.away:                                                       # more of the trunk goes to RAM, so the shares change
                    self.close()
                    c.away, c.away_gb, c.key = away, sum(S.layer_sizes(c.file)[i] for i in away) / 1e9, (*c.key[:-1], tuple(away))
                    S.check_ram(c.ram_gb, c.index, c.away_gb)
                    c.stay, c.ring = S.split_ram(c.ram_gb, c.disk, c.index, c.away_gb)
                c.card_gb = min(card, max(0., c.card_gb - 2.5))                          # another program took some: try again with a smaller share
                self.setup = c

    def _clip(self, c, text, first, shape, say, check, progress):
        start, steps = time.time(), len(c.budget)
        loader = self._open(say)
        check()
        say("Loading the trunk")
        model = Model(c.file, c.device, check, self.trunk)
        clip = Clip(model, text, *shape)
        plan = make_plan(c.index, c.budget)
        torch.cuda.reset_peak_memory_stats()
        loader.start(plan, steps, c.card_gb)
        done, t0, least = 0, time.time(), [1e30]

        def tick():
            nonlocal done
            done += 1
            check()
            least[0] = min(least[0], torch.cuda.mem_get_info(c.device)[0])
            progress(done, LAYERS * steps, None)

        def after(i, clean):
            self.step, passed = i + 1, time.time() - t0
            if i < 2:
                torch.cuda.empty_cache()                     # ComfyUI's cudaMallocAsync keeps blocks beyond CardLimit; now all sizes were seen once
            progress(done, LAYERS * steps, clean)
            note = f", {loader.waited / (i + 1):.1f} s of it waiting for the SSD" if loader.waited > .1 * passed else ""
            say(f"Step {i + 1} of {steps}, {passed / (i + 1):.1f} s per step{note}. SSD {c.disk:.1f} GB/s, {c.budget[i]:g} bits, {c.card_gb:g} GB on the card")

        view = SimpleNamespace(get=lambda key: loader.get(key, check), release=loader.release)   # while it waits for a head, the user can stop the run
        video, audio = (x.cpu() for x in sample(model, view, plan, clip, c.levels, first, tick, after))
        torch.cuda.synchronize()
        rss, pinned = S.used_ram_gb()
        r = self.report = dict(load_seconds=t0 - start, step_seconds=(time.time() - t0) / steps, waited=loader.waited, bits=plan.means, card_gb=c.card_gb, disk=c.disk,
                               read_gb=[round(x / 1e9, 1) for x in loader.per_step], card_used_gb=torch.cuda.max_memory_allocated() / 1e9,
                               card_taken_gb=torch.cuda.max_memory_reserved() / 1e9, card_least_free_gb=least[0] / 1e9, ram_gb=rss, torch_pinned_gb=pinned,
                               pinned_gb=(loader.host_bytes + (self.trunk.size if self.trunk else 0)) / 1e9, layers_in_ram=len(c.away))
        log.info("Clip done: %.0f s to load, %.1f s per step (%.1f s waiting for the SSD). Read per step: %s GB. Card: PyTorch took %.1f GB, at least %.1f GB "
                 "stayed free. RAM of this process: %.1f GB, of which this pack %.1f GB; %.2f GB more pinned by PyTorch.", r["load_seconds"], r["step_seconds"],
                 loader.waited / steps, r["read_gb"], r["card_taken_gb"], r["card_least_free_gb"], rss, r["pinned_gb"], pinned)
        return video, audio


def _ahead(session):
    """The background thread of prepare(). It holds the session only while it works, so that a dropped node can go."""
    s = session()
    if s is None:
        return
    try:
        with torch.no_grad(), torch.cuda.device(s.setup.device):
            c, t = s.setup, time.time()
            loader = s._open()
            opened, plan = time.time() - t, make_plan(c.index, c.budget)
            read = loader.warm(plan, c.card_gb, lambda: s.warming)
            log.info("While the text was encoded: RAM reserved in %.0f s, %.0f GB of the first step read in %.0f s", opened, read / 1e9, time.time() - t - opened)
    except BaseException as e:
        s.failed = e
