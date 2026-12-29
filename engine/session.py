"""One clip or several from the settings, and what stays in RAM until the next one.

prepare() runs before the text is encoded: it checks everything, then fetches a part of the first step in the background.
run() makes the clips: as many at once as fit and pay off, the others after them."""
import contextlib
import gc
import logging
import threading
import time
import traceback
import weakref
from pathlib import Path
from types import SimpleNamespace

import torch

from . import kernels, lora, precision, references as R, settings as S
from .clips import share_out
from .layout import FPS, LAYERS, lengths, token_count
from .loader import THREADS, Loader, make_plan
from .one_size import OneSizeLoader
from .model import Clip, Model
from .steps import sample, schedule
from .system import names_the_test
from .trunk import Trunk

log = logging.getLogger("MAGI-2 Home")
STATS = Path(__file__).parent / "audio_latent_stats.safetensors"
OPTIONS = dict(read_ahead="auto", retries=3, keep_free_gb=S.KEEP)
_holder = lambda: None                              # weak: the session that holds RAM now. Two shares would not fit.


FULL = "The card ran out of memory in step {}. Choose a smaller or shorter clip, or close other programs that use the card. {}"


def _fit(e, width, height, seconds, fps, refs):
    """What would fit, after a CardFull."""
    fits = max((i / 2 for i in range(2, int(2 * seconds) + 1) if token_count(width, height, i / 2, S.TEXT, fps, refs) + 1000 <= e.tokens - 100), default=0)
    return f"At {width} x {height}, " + (f"up to {fits:g} s should fit." if fits else "not even 1 s fits by our calculation.")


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

    @names_the_test
    def prepare(self, experts, trunk, width, height, seconds, ram_gb, card_gb=None, ssd_gb_s=None, bits=None, quality="balanced", trunk_layers=None, fps=FPS, levels=None, refs=None, device=None,
                say=lambda text: None, ahead=True, check=lambda: None, options=None, clips=1, loras=(), min_bits=None):
        """Checks the files, the memory and the SSD, and chooses what is on auto. The prompt has no part in it: a seed and settings
        give the same clip whatever ran before. With `ahead`, a thread then reserves the RAM and starts to read. options: see OPTIONS.
        loras: [{"path", "strength", "skip"}]. min_bits: the fewest bits that an expert may get, see settings.least_bits."""
        global _holder
        self._join()
        levels, options, notes = levels or schedule(), {**OPTIONS, **(options or {})}, []
        wish = str(experts), str(trunk), width, height, seconds, ram_gb, card_gb, ssd_gb_s, bits, quality, trunk_layers, fps, levels, R.count(refs), str(device), options, clips, _named(loras), min_bits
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
        size, more = token_count(width, height, seconds, S.TEXT, fps, refs), R.count(refs)
        if more:
            say(f"The references add {more:,} tokens to the {size - more:,} of {'the' if clips == 1 else 'every'} clip: about {more / (size - more):.0%} more for the card to compute in every step")
        keep, slow = list(self.key[-1]) if self.key else None, S.slower(device)
        held = ((self.loader.host_bytes if self.loader else 0) + (self.trunk.size if self.trunk else 0)) / 1e9
        pictures = fps * seconds * width * height * 12 / 1e9 * (clips + 1) / 2     # all clips are there as pictures, and one of them twice
        if ssd_gb_s is None:
            say("Testing the SSD")
        disk = ssd_gb_s or S.disk_speed(index)
        together = 1 if clips == 1 or card_gb is not None else share_out(clips, size, file, index, device, disk, ram_gb, held, pictures, quality, bits, slow, levels[0], trunk_layers, keep, options["keep_free_gb"], loras=loras, min_bits=min_bits)
        tight = None
        try:
            card, away = S.choose_card(card_gb, size + 1000, file, index, device, lora.size_gb(loras), trunk_layers, keep, together, options["keep_free_gb"])
        except S.CardFull as e:
            (card, away), together, tight = e.plan, 1, _fit(e, width, height, seconds, fps, refs)
            S.not_tested(f"{e.line} {tight}")
        away_gb, asked = sum(S.layer_sizes(file)[i] for i in away) / 1e9 + lora.size_gb(loras, True), ram_gb
        if ram_gb is None:                                                         # auto: once chosen it stays, while the PC has room left
            stays = lambda free: held and self.key[-1] == tuple(away) and free > S.leave_gb(pictures) - 2
            free = S.free_ram_gb()
            if not stays(free):
                free = S.settled_ram_gb(check)
            ram_gb = self.key[2] if stays(free) else S.auto_ram(index, free, held, pictures)
        key = str(experts), str(trunk), ram_gb, ssd_gb_s, str(device), index["id"], together, lora.size_gb(loras, True), tuple(away)      # LoRAs on experts take RAM too
        if self.key != key:                                                        # also when a clip needs another number of layers in RAM
            self.close()
        if self.loader is None:
            S.check_ram(ram_gb, index, away_gb, asked is None, check)
        held = ((self.loader.host_bytes if self.loader else 0) + (self.trunk.size if self.trunk else 0)) / 1e9
        early, why = S.ahead_now(options["read_ahead"], ram_gb, index, away_gb, held)
        stay, ring = S.split_ram(ram_gb, disk, index, away_gb, together)
        budget = S.choose_bits(size, disk, stay + card, quality, slow, levels[0], bits == "rise", together) if bits in (None, "rise") else list(bits)
        most = max(float(n) for n in index["levels"])
        if max(budget) > most:
            notes.append(f"{most:g} bits at most, because magi2_experts_2bit_to_4bit is missing.")
        least = S.least_bits(min_bits, levels[0], loras, bits not in (None, "rise"))
        if max(least) > 1:
            notes.append(f"No expert gets less than {max(least):g} bits" + (", because a LoRA is used with few steps: experts at 1 bit left coloured streaks there." if min_bits is None else ".") + " Setting: min_bits.")
        budget = [min(max(b, m), most) for b, m in zip(budget, least)]
        if "bits" in index:
            budget, notes = [index["bits"]] * steps, [f"This is Alisson's {'QTIP' if index['forms'][0][0][0] < 4 else '4-bit'} file, with {index['bits']:g} bits for every expert: quality, bits and min_bits change nothing."]
        needs = S.host_gb(0., index, away_gb) - S.L.HEADS * index["side_bytes"] / 1e9
        if asked is not None and asked < needs - .5:
            notes.append(f"ram_gb is {asked:g}, but this clip needs at least {needs:.0f} GB of RAM.")
        if bits is None and len(budget) > 1 and budget[0] == budget[1] and max(least) == 1 and "bits" not in index:
            notes.append("The first step takes as many bits as the others: with this noise schedule it already shapes the clip.")
        for note in notes:
            log.info(note)
        work = [slow * together * S.gpu_seconds(size)] * steps
        total = sum(max(w, r) for w, r in zip(work, precision.seconds(budget, stay + card, disk, 0, index.get("gb"))))
        chosen = precision.text(budget)
        if "4" not in index["levels"] and "bits" not in index:
            log.info("magi2_experts_2bit_to_4bit.safetensors is not there: no expert gets more than 2 bits. We judged clips only with all three files.")
        log.info("%d tokens, SSD %.1f GB/s, %.1f GB of experts in RAM (and %.1f GB on their way) and %.1f GB on the card. Bits per weight in the steps: %s. "
                 "About %.0f s for the %d steps, %.0f s of it waiting for the SSD.",
                 size, disk, stay, ring, card, chosen, total, steps, total - sum(work))
        if clips > 1:
            line = f"{clips} clips, {'all' if together == clips else together} at once{'' if together == clips else ', the others after them'}"
            log.info(line + ". Clips at once share one reading of the experts in every step.")
            say(line)
        if away:
            log.info("The card is too small for the whole trunk: %d of its %d layers, %.1f GB, wait in RAM and come to the card in every step.", len(away), LAYERS, away_gb)
        if total > 1.5 * sum(work) and disk < 3.4:                                # a good SSD that is merely slower than the card is no reason to warn
            time_ = lambda s: f"{s / 60:.0f} minutes" if s > 90 else f"{s:.0f} seconds"
            slow_ssd = (f"The SSD with the experts reads only {disk:.2g} GB/s, so the {steps} steps take about {time_(total)} instead of {time_(sum(work))}: "
                        "move the experts' files to a faster NVMe SSD, or give the node more RAM.")
            log.warning(slow_ssd)
            say(slow_ssd)
        self.setup = SimpleNamespace(wish=wish, file=file, index=index, key=key, device=device, ram_gb=ram_gb, stay=stay, ring=ring, card_gb=card,
                                     auto=card_gb is None and trunk_layers is None, away=away, away_gb=away_gb, tokens=size + 1000, ref_tokens=more, ref_pictures=0 if refs is None else len(refs.images), together=together,
                                     budget=budget, least=least, chosen=chosen, disk=disk, levels=levels, fps=fps, options=options, notes=notes, loras=list(loras), tight=tight,
                                     asked=dict(quality=quality, asked_bits="file" if "bits" in index else bits if bits in (None, "rise") else "own", auto_ram=asked is None, auto_card=card_gb is None, auto_layers=trunk_layers is None, auto_disk=ssd_gb_s is None))
        _holder = weakref.ref(self)
        if not ahead:
            early, why = False, "the text was there already"
        self.setup.read_ahead = early, why
        if ahead:
            log.info("Reading the experts while the text is encoded: %s (%s). Setting: read_ahead.", "yes" if early else "no", why)
        if early:
            self.warming, self.failed = True, None
            self.thread = threading.Thread(target=_ahead, args=(weakref.ref(self),), daemon=True, name="MAGI-2 ahead")
            self.thread.start()
        return self.setup

    def _open(self, say=lambda text: None):
        """The loader with its RAM share, the same one as long as the settings did not change."""
        c = self.setup
        if self.loader is None:
            say(f"Reserving {S.host_gb(c.ram_gb, c.index, c.away_gb):.0f} GB of RAM. If ComfyUI closes now, another program needed the RAM too: lower ram_gb")
            if c.away and self.trunk is None:
                self.trunk = Trunk(c.file, c.away, c.device)
            try:
                self.loader, self.key = (OneSizeLoader if "slot" in c.index else Loader)(c.index, c.stay, c.device, ring_gb=c.ring), c.key
            except BaseException:
                if self.trunk is not None:
                    self.trunk.close()
                    self.trunk = None
                raise
        return self.loader

    # ---- the clip

    @names_the_test
    @S.L.fewer_threads()
    def run(self, text, experts, trunk, width, height, seconds, seed, ram_gb, card_gb=None, ssd_gb_s=None, bits=None, quality="balanced", trunk_layers=None,
            fps=FPS, levels=None, frames=None, sound=None, noise=None, refs=None, drive=None, device=None, say=lambda text: None, check=lambda: None, progress=lambda done, total, clean: None, options=None,
            loras=(), min_bits=None):
        """Video and sound latents on the CPU. ram_gb, card_gb, ssd_gb_s and bits: None chooses them. levels: from
        steps.schedule(), None is the model's own. frames: given latent frames, {number: normalised Wan 2.2 latent [48, 1, h, w]}, -1 is the
        last one. sound: the given beginning of the sound, normalised [n, 64]; what is longer than the clip is not used.
        noise: video [48, T, h, w] and sound [A, 64] to start from, None makes them from the seed. refs: latents of
        references.py. `check` may raise to stop the run.
        With lists of texts, seeds and noise (or None), one of each per clip, it returns a list of such pairs. They share frames, sound and refs.
        drive: another sampler leads. text is then a list of what that sampler asks for, levels has one entry per pass of the model, and drive(call) returns
        the result, with call(number of the text, video, sound, video's noise level, sound's noise level) -> their velocities.
        It keeps given frames and sound itself."""
        several = isinstance(text, list) and drive is None
        texts, seeds, noise = (text, seed, noise or [None] * len(text)) if several else (text if drive else [text], [seed], [noise])
        if not texts or (several and not len(texts) == len(seeds) == len(noise)) or any(t.ndim != 2 or t.shape[1] != 5120 or not len(t) for t in texts):
            raise S.SetupError("The text input is not a MAGI-2 text embedding. Connect 'MAGI-2 Home Text Encode'.")
        given, sound = given_parts(frames, sound, width, height, seconds, fps)
        levels = levels or schedule()
        self._join(check)
        if self.failed:
            failed, self.failed, self.setup = self.failed, None, None
            raise failed
        clips, self.reports = len(texts) if several else 1, []
        if self.setup is None or self.setup.wish != (str(experts), str(trunk), width, height, seconds, ram_gb, card_gb, ssd_gb_s, bits, quality, trunk_layers, fps, levels, R.count(refs), str(device),
                                                     {**OPTIONS, **(options or {})}, clips, _named(loras), min_bits):
            self.prepare(experts, trunk, width, height, seconds, ram_gb, card_gb, ssd_gb_s, bits, quality, trunk_layers, fps, levels, refs, device, say, ahead=False, check=check, options=options, clips=clips,
                         loras=loras, min_bits=min_bits)
        c = self.setup
        with torch.inference_mode(False), torch.no_grad(), torch.cuda.device(device):    # the loader's threads must write into these tensors
            own = {id(t): t.detach().float().clone() for t in texts}                     # clips with the same text share it
            texts, made = [own[id(t)] for t in texts], []
            put = lambda x: x.detach().to(device, torch.float32, copy=True)
            given = dict(refs=R.ready(refs, STATS, device) if R.count(refs) else None, frames={i: put(x) for i, x in given.items()},
                         sound=None if sound is None else put(sound))
            tries = 0
            while True:
                self.step, c.tries = 0, tries
                try:
                    with S.CardLimit(device, c.options["keep_free_gb"]) if not c.tight else contextlib.nullcontext():       # by calculation it does not fit: PyTorch may take all there is
                        wanted = list(zip(texts, seeds, noise)) if drive is None else [(t, seeds[0], noise[0]) for t in texts]
                        result = self._clips(c, made, wanted, given, (width, height, seconds, fps), say, check, progress, drive)
                    return result if several or drive else result[0]
                except torch.cuda.OutOfMemoryError as e:
                    traceback.clear_frames(e.__traceback__)                              # they hold the model
                    if c.tight and c.auto:
                        raise S.SetupError(FULL.format(self.step + 1, c.tight)) from None
                    if not c.auto or self.step > 1 or tries >= c.options["retries"]:
                        raise S.SetupError(f"The card ran out of memory in step {self.step + 1}. " + ("Another program probably took some of it during the clip: close it, or raise keep_free_gb, and start the clip again. " if self.step > 1 else "")
                                           + (("Or choose" if self.step > 1 else "Choose") + " a smaller or shorter clip." if c.auto else "Set trunk_layers and card_gb to -1, or lower them.")) from None
                    tries += 1
                except BaseException as e:
                    traceback.clear_frames(e.__traceback__)
                    if c.tight and isinstance(e, RuntimeError) and S.card_was_full(e):
                        raise S.SetupError(FULL.format(self.step + 1, c.tight)) from None
                    raise
                finally:
                    self.setup = None                                                    # the next clip looks at the PC again
                    if self.loader is not None:
                        self.loader.stop()
                    gc.collect()
                    torch.cuda.empty_cache()
                say("The card is fuller than expected: trying again with a smaller share for the experts")
                while True:
                    try:
                        card, away = S.choose_card(None, c.tokens, c.file, c.index, device, 2.5 * tries + lora.size_gb(c.loras), clips=c.together, spare=c.options["keep_free_gb"])
                        break
                    except S.CardFull as e:
                        if c.together == 1:                                              # the last try: the least that can be on the card, without a limit
                            (card, away), c.tight = e.plan, _fit(e, width, height, seconds, fps, refs)
                            S.not_tested(e.line)
                            break
                        c.together -= 1
                if away != c.away:                                                       # more of the trunk goes to RAM, so the shares change
                    self.close()
                    c.away, c.away_gb, c.key = away, sum(S.layer_sizes(c.file)[i] for i in away) / 1e9 + lora.size_gb(c.loras, True), (*c.key[:-1], tuple(away))
                    S.check_ram(c.ram_gb, c.index, c.away_gb, check=check)
                    c.stay, c.ring = S.split_ram(c.ram_gb, c.disk, c.index, c.away_gb, c.together)
                c.card_gb = min(card, max(0., c.card_gb - 2.5))                          # another program took some: try again with a smaller share
                self.setup = c

    def _clips(self, c, made, wanted, given, shape, say, check, progress, drive=None):
        """Appends the video and the sound of every clip that is not in `made` yet, and returns them all. With `drive`: what that returns.
        given: references, frames and sound, for all clips."""
        start, count, (*size, fps) = time.time(), len(wanted), shape
        loader = self._open(say)
        check()
        say("Loading the trunk")
        model = Model(c.file, c.device, check, self.trunk, lora.load(c.loras, c.file, c.device, log.info))
        if count > 1:
            model.project(*(text for text, _, _ in wanted))
        clips = lambda some: [Clip(model, text, *size, seed, fps, noise, **given) for text, seed, noise in some]
        if drive is not None:
            return self._group(c, model, clips(wanted), size, fps, [seed for _, seed, _ in wanted[:1]], 0, 1, start, say, check, progress, drive)
        while len(made) < count:
            left = count - len(made)
            at = slice(len(made), len(made) + -(-left // -(-left // c.together)))              # groups of nearly the same size
            made += self._group(c, model, clips(wanted[at]), size, fps, [seed for _, seed, _ in wanted[at]], len(made), count, start, say, check, progress)
            start = time.time()
        return made

    def _group(self, c, model, clips, size, fps, seeds, before, count, start, say, check, progress, drive=None):
        """Clips that share one reading of the experts. before: how many are finished, of `count`."""
        self.step, loader, steps = 0, self.loader, len(c.budget)
        plan = make_plan(c.index, c.budget, c.least)
        torch.cuda.reset_peak_memory_stats()
        loader.start(plan, steps, c.card_gb)
        done, t0, clock, earlier = 0, time.time(), [(0., 0.)], ([], [], 0.)        # earlier: what a plan before this one used
        total, some = LAYERS * steps * count, len(clips)                            # a layer counts once for every clip
        spare = S.Spare(c.device, c.options["keep_free_gb"], clips[0].T)           # looks after every clip's part, so one clip's growth is enough
        model.look = spare if some > 1 else lambda layer: None                      # one clip: tick() looks
        which = "" if count == 1 else f"Clip {before + 1}: " if some == 1 else f"Clips {before + 1} to {before + some}: "

        def tick():
            nonlocal done
            done += 1
            check()
            spare((done - 1) % LAYERS)
            progress(LAYERS * steps * before + done * some, total, None)

        def after(i, clean):
            self.step, passed = i + 1, time.time() - t0
            progress(LAYERS * steps * before + done * some, total, clean if count > 1 or clean is None else clean[0])
            waited = earlier[2] + loader.waited()
            clock.append((passed, waited))
            note = f", {waited / (i + 1):.1f} s of it the card waited for the SSD" if waited > .1 * passed else ""
            say(f"{which}{'Pass' if drive else 'Step'} {i + 1} of {max(steps, i + 1)}, {passed / (i + 1):.1f} s per {'pass' if drive else 'step'}{note}. SSD {c.disk:.1f} GB/s, {(earlier[0] + plan.means)[i]:.3g} bits, {c.card_gb:g} GB on the card")

        view = SimpleNamespace(get=lambda key: loader.get(key, check), release=loader.release)   # while it waits for a head, the user can stop the run
        if drive is None:
            result = [tuple(x.cpu() for x in state) for state in sample(model, view, plan, clips, c.levels, tick, after)]
        else:
            passes, left = 0, steps

            def call(which, video, sound, video_level, sound_level):
                nonlocal passes, left, plan, earlier
                if not left:                                 # a sampler that chooses its own number of steps wants more of them
                    old, left = plan, 8
                    for i in list(old.coming):
                        old.learn(i)
                    torch.cuda.synchronize()
                    earlier = earlier[0] + old.means, earlier[1] + loader.per_step[:len(old.means)], earlier[2] + loader.waited()
                    loader.stop()
                    plan = make_plan(c.index, [c.budget[-1]] * left, [c.least[-1]] * left)
                    plan.score = old.score
                    loader.start(plan, left, c.card_gb)
                v, = model.step([clips[which]], [(video, sound)], video_level, sound_level, plan, view, tick)
                if not (torch.isfinite(v[0]).all() & torch.isfinite(v[1]).all()).item():
                    raise FloatingPointError(f"Pass {passes + 1} gave values that are not numbers. Check the model files.")
                after(passes, None)
                passes, left = passes + 1, left - 1
                return v
            result = drive(call)
        torch.cuda.synchronize()
        rss, pinned, waited = *S.used_ram_gb(), earlier[2] + loader.waited()
        passes = len(clock) - 1
        means, read = (earlier[0] + plan.means)[:passes], (earlier[1] + list(loader.per_step))[:passes]
        clock[-1] = clock[-1][0], waited
        r = self.report = dict(load_seconds=t0 - start, step_seconds=(time.time() - t0) / passes, waited=waited, bits=means, card_gb=c.card_gb, disk=c.disk,
                               read_gb=[round(x / 1e9, 1) for x in read], card_used_gb=torch.cuda.max_memory_allocated() / 1e9,
                               card_taken_gb=torch.cuda.max_memory_reserved() / 1e9, card_least_free_gb=spare.least / 1e9, keep_free_gb=c.options["keep_free_gb"], emptied=spare.times,
                               emptied_seconds=spare.seconds, ram_gb=rss, torch_pinned_gb=pinned,
                               pinned_gb=(loader.host_bytes + (self.trunk.size if self.trunk else 0)) / 1e9, layers_in_ram=len(c.away), layers=LAYERS, clips=some, which=which,
                               width=size[0], height=size[1], frames=(clips[0].grid[0] - 1) * 4 + 1, fps=fps, seed=seeds, tokens=c.tokens - 1000, ref_tokens=c.ref_tokens, ref_pictures=c.ref_pictures, chosen=c.chosen, stay=c.stay, ring=c.ring,
                               side=S.L.HEADS * c.index["side_bytes"] / 1e9, away_gb=c.away_gb, threads=THREADS, reader=S.L.library().name, torch_threads=(torch.get_num_threads(), torch.get_num_threads() == S.L.processor_limit()), direct=loader.direct, budget=c.budget, read_ahead=c.read_ahead, tries=c.tries, notes=c.notes,
                               kernels=kernels.cards(), ram_whole=S.whole_ram_gb(), rows=[(b, n / 1e9, z[0] - a[0], z[1] - a[1]) for b, n, a, z in zip(means, read, clock, clock[1:])], **c.asked)
        self.reports.append(r)
        log.info(which + ("Done: " if count > 1 else "Clip done: ") + "%.0f s to load, %.1f s per step (%.1f s of it the card waited for the SSD). Read per step: %s GB. Card: PyTorch took %.1f GB, at least %.1f GB "
                 "stayed free; its pool was emptied %d times, %.1f s in all. RAM of this process: %.1f GB, of which this pack %.1f GB; %.2f GB more pinned by PyTorch. Kernels for %s.", r["load_seconds"], r["step_seconds"],
                 waited / passes, r["read_gb"], r["card_taken_gb"], r["card_least_free_gb"], spare.times, spare.seconds, rss, r["pinned_gb"], pinned, r["kernels"])
        return result


def given_parts(frames, sound, width, height, seconds, fps):
    """Checks the frames and the sound that run() was given. Returns the frames with numbers from 0 up, and the sound, no longer than the clip."""
    (length, sounds), given = lengths(seconds, fps), {}
    for i, frame in (frames or {}).items():
        if tuple(frame.shape) != (48, 1, height // 16, width // 16):
            name = {0: "first frame", -1: "last frame"}.get(i, f"latent frame {i}")
            size = f"{frame.shape[-1] * 16} x {frame.shape[-2] * 16}" if frame.ndim == 4 and tuple(frame.shape[:2]) == (48, 1) else f"a latent of shape {tuple(frame.shape)}"
            raise S.SetupError(f"The {name} is {size}, but the clip is {width} x {height}. Both must have the same size.")
        if not -length <= i < length or i % length in given:
            raise S.SetupError("The clip is too short for a first and a last frame. Make it longer.")
        given[i % length] = frame
    if sound is not None and (sound.ndim != 2 or sound.shape[1] != 64 or not len(sound)):
        raise S.SetupError(f"The given sound is not a MAGI-2 sound latent: it has the shape {tuple(sound.shape)}.")
    return given, None if sound is None else sound[:sounds]


def _named(loras):
    return tuple((str(l["path"]), float(l["strength"]), tuple(l.get("skip", ()))) for l in loras)


@S.L.fewer_threads()
def _ahead(session):
    """The background thread of prepare(). It holds the session only while it works, so that a dropped node can go."""
    s = session()
    if s is None:
        return
    try:
        with torch.no_grad(), torch.cuda.device(s.setup.device):
            c, t = s.setup, time.time()
            loader = s._open()
            opened, plan = time.time() - t, make_plan(c.index, c.budget, c.least)
            read = loader.warm(plan, c.card_gb, lambda: s.warming)
            log.info("While the text was encoded: RAM reserved in %.0f s, %.0f GB of the first step read in %.0f s", opened, read / 1e9, time.time() - t - opened)
    except BaseException as e:
        s.failed = e
