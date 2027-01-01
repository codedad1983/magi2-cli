"""CPU checks with made-up voices, steps, noise and music.
python tests/test_mix_sound.py            the sound
python tests/test_mix_sound.py COMFYUI    videos too, through ComfyUI, without a card"""
import sys
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import scipy.ndimage
import scipy.signal
import torch
from scipy.signal import lfilter

package = types.ModuleType("magi2_mix_test")
package.__path__ = [str(Path(__file__).resolve().parents[1])]
sys.modules[package.__name__] = package
from magi2_mix_test import mix_sound_node
comfy_mark = types.ModuleType("comfy_execution.graph_utils")         # ComfyUI's mark for "nothing goes on from here"
comfy_mark.ExecutionBlocker = lambda message: ("stopped", message)
sys.modules["comfy_execution"] = types.ModuleType("comfy_execution")
sys.modules[comfy_mark.__name__] = comfy_mark
from magi2_mix_test.engine import mix_sound as M
from magi2_mix_test.engine.sound_finish import to_loudness, true_peaks

RATE = M.RATE


def noises_under(voice, noises, noises_db=0., lower_under_voice=4., keep_from_voice=M.ALL, **more):
    """Noises from another model, without the loudness of the whole: so the clip's own samples can be compared"""
    return M.mix(voice, noises, M.NOISES, noises_db, lower_under_voice, keep_from_voice, **{"shorter": M.ONCE, "fade_out": 0., **more})


VOWELS = (300, 2200, 2900), (700, 1200, 2600), (500, 1800, 2500), (350, 800, 2300)


def resonance(x, hz, width):
    r = np.exp(-np.pi * width / RATE)
    return lfilter([1 - r], [1, -2 * r * np.cos(2 * np.pi * hz / RATE), r * r], x)


def syllable(rng, seconds, pitch):
    t = np.arange(round(seconds * RATE)) / round(seconds * RATE)
    beats = np.diff(np.floor(np.cumsum(pitch * (1 + .12 * np.sin(np.pi * t) - .1 * t) / RATE)), prepend=0)
    beats = lfilter([1], [1, -.97], beats)
    x = sum(a * resonance(beats, hz, width) for hz, width, a in zip(VOWELS[rng.integers(4)], (80, 100, 140), (1, .6, .35)))
    return x / np.abs(x).max() * np.minimum(1, 8 * np.minimum(t, 1 - t))


def sentence(rng, pitch=200, words=7):
    parts = []
    for _ in range(words):
        parts += [.03 * rng.standard_normal(round(rng.uniform(.03, .09) * RATE)), rng.uniform(.5, 1) * syllable(rng, rng.uniform(.1, .25), pitch * rng.uniform(.85, 1.2))]
    return .3 * np.concatenate(parts)


def step(rng, loud=.8):
    """A thump, the ringing floor and a click"""
    t = np.arange(round(.35 * RATE)) / RATE
    x = np.sin(2 * np.pi * rng.uniform(60, 250) * t) * np.exp(-t / rng.uniform(.015, .1)) + .3 * np.sin(2 * np.pi * rng.uniform(300, 900) * t) * np.exp(-t / .03)
    x += rng.standard_normal(t.size) * (.6 * np.exp(-t / .012) + .15 * np.exp(-t / .06))
    return loud * x / np.abs(x).max()


def scene(rng, seconds, parts=(), floor=.002):
    x = floor * rng.standard_normal(round(seconds * RATE))
    for at, part in parts:
        i = round(at * RATE)
        x[i:i + part.size] += part[:x.size - i]
    return np.stack([x, x]).astype(np.float32)


def talk(rng, pitch=200, floor=.002):
    """Two sentences with a pause of 1.5 s -> sound, their seconds"""
    a, b = sentence(rng, pitch), sentence(rng, pitch, 4)
    one, two = (.5, .5 + a.size / RATE), (2 + a.size / RATE, 2 + (a.size + b.size) / RATE)
    return scene(rng, two[1] + .8, [(one[0], a), (two[0], b)], floor), (one, two)


def audio(wave, rate=RATE):
    wave = torch.as_tensor(np.array(wave), dtype=torch.float32)
    return {"waveform": wave if wave.ndim == 3 else wave[None], "sample_rate": rate}


def rms(x):
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


def db(a, b):
    return 20 * np.log10(rms(a) / rms(b))


def part(x, start, end):
    return x[:, round(start * RATE):round(end * RATE)]


class SpeechTests(unittest.TestCase):
    def test_voices_are_found_and_pauses_stay_free(self):
        for pitch in (100, 150, 210, 300, 380):
            for seed in range(4):
                wave, times = talk(np.random.default_rng(seed), pitch)
                speaks = M.curve(M.speech(wave), wave.shape[1])
                t = np.arange(wave.shape[1]) / RATE
                for a, b in times:
                    self.assertGreater((speaks[(t > a) & (t < b)] > .5).mean(), .95, (pitch, seed))
                self.assertEqual(speaks[(t > times[0][1] + .65) & (t < times[1][0] - .4)].max(), 0, (pitch, seed))

    def test_steps_are_not_speech(self):
        for seed in range(40):
            rng = np.random.default_rng(seed)
            self.assertEqual(M.speech(scene(rng, 5, [(a, step(rng, rng.uniform(.3, .95))) for a in np.arange(.4, 4.6, .55)])), [], seed)

    def test_steps_beside_a_voice(self):
        for seed in range(8):
            rng = np.random.default_rng(seed)
            words = sentence(rng)
            end = 1 + words.size / RATE
            speaks = M.curve(M.speech(scene(rng, end + 3, [(1, words)] + [(a, step(rng)) for a in np.arange(.2, end + 2.6, .5)])), round((end + 3) * RATE))
            self.assertGreater((speaks[RATE:round(end * RATE)] > .5).mean(), .95, seed)
            self.assertEqual(speaks[round((end + .7) * RATE):].max(), 0, seed)

    def test_rain_glass_and_hum_are_not_speech(self):
        t = np.arange(5 * RATE) / RATE
        for seed in range(8):
            rng = np.random.default_rng(seed)
            glass = .5 * np.sin(2 * np.pi * rng.uniform(500, 3000) * t[:RATE]) * np.exp(-t[:RATE] / .3)
            pitch = rng.uniform(80, 250)
            horn = sum(.1 * np.sin(2 * np.pi * pitch * k * t[:2 * RATE]) / k for k in range(1, 12))
            for name, wave in {"rain": scene(rng, 5, floor=.1), "glass": scene(rng, 5, [(1, glass)]), "hum": scene(rng, 5, [(1, horn)])}.items():
                self.assertEqual(M.speech(wave), [], (name, seed))


class MixTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3)
        self.voice, (self.one, self.two) = talk(self.rng)
        self.noises = scene(self.rng, self.voice.shape[1] / RATE, floor=.1)

    def test_loudness_meter(self):
        t = np.arange(3 * RATE) / RATE
        tone = np.stack([np.sin(2 * np.pi * 997 * t), 0 * t])
        self.assertAlmostEqual(M.loudness(tone), -3.01, delta=.02)      # the standard's own example
        self.assertAlmostEqual(M.loudness(np.concatenate((tone, np.zeros((2, 5 * RATE))), 1)), -3.01, delta=.3)
        self.assertEqual(M.loudness(np.zeros((2, RATE))), -np.inf)

    def test_level_and_lowering(self):
        pause, words = (self.one[1] + .7, self.two[0] - .45), (self.one[0] + .1, self.one[1] - .1)
        self.voice, _ = talk(np.random.default_rng(3), floor=0)         # silent pauses say nothing about the noises: the voice sets the level
        self.assertIn("to fit the voice", noises_under(self.voice, self.noises)[1])
        heard = lambda **k: noises_under(self.voice, self.noises, **k)[0] - self.voice
        plain, usual, louder = heard(lower_under_voice=0), heard(), heard(noises_db=3)
        said = M.loudness(self.voice * M.curve(M.speech(self.voice), self.voice.shape[1]))
        self.assertAlmostEqual(M.loudness(plain), said - M.UNDER, delta=.3)
        self.assertAlmostEqual(db(part(usual, *pause), part(plain, *pause)), 0, delta=.05)
        self.assertAlmostEqual(db(part(usual, *words), part(plain, *words)), -4, delta=.05)
        self.assertAlmostEqual(db(part(louder, *pause), part(usual, *pause)), 3, delta=.05)

    def test_quiet_noises_are_raised_only_so_far(self):
        quiet = self.noises * .01
        self.voice, _ = talk(np.random.default_rng(3), floor=0)
        self.assertAlmostEqual(db(noises_under(self.voice, quiet, lower_under_voice=0)[0] - self.voice, quiet), M.MOST, delta=.1)

    def levels(self, wave, free=None):
        """LUFS of the quiet and of the loudest tenths of a second"""
        power = np.diff(M.heard(wave)[::RATE // 10]) / (RATE // 10)
        power = np.sort(power if free is None else power[free[:power.size]])
        return M.level(np.percentile(power, 30)), M.level(power[-3:].mean())

    def steps(self, loud, floor):
        rng = np.random.default_rng(1)
        return scene(rng, 6, [(a, step(rng, loud)) for a in np.linspace(.4, 5.4, 6)], floor)

    def test_room_steps_and_rain_as_loud_as_in_the_voice_track(self):
        room, loud_room = scene(self.rng, 6, floor=.003), scene(self.rng, 6, floor=.05)
        rain, loud_rain = scene(self.rng, 6, floor=.03), scene(self.rng, 6, floor=.2)
        steps = self.steps(.05, .003)
        added = lambda voice, noises: noises_under(voice, noises)[0] - voice
        for voice, noises in ((room, loud_room), (rain, loud_rain)):
            self.assertAlmostEqual(self.levels(added(voice, noises))[0], self.levels(voice)[0], delta=.5)
        self.assertAlmostEqual(self.levels(added(steps, loud_room))[0], self.levels(room)[0], delta=1)       # a few steps don't raise the room
        self.assertAlmostEqual(self.levels(added(steps, self.steps(.5, .0003)))[1], self.levels(steps)[1], delta=2)     # steps as loud as steps, though the other room is silent
        self.assertLess(self.levels(added(steps, self.steps(.5, .05)))[0], self.levels(room)[0] + 1)         # both louder: the room decides
        only = added(room, self.steps(.5, .003))                        # steps that MAGI-2 forgot stay steps
        self.assertGreater(self.levels(only)[1], self.levels(room)[1] + 15)

    def test_anchor_in_the_pauses_of_a_voice(self):
        out, line = noises_under(self.voice, self.noises)
        free = np.zeros(self.voice.shape[1] * 10 // RATE, bool)
        free[int(10 * self.one[1]) + 8:int(10 * self.two[0]) - 5] = True
        self.assertAlmostEqual(self.levels(out - self.voice, free)[0], self.levels(self.voice, free)[0], delta=.5)
        self.assertIn("as loud as the clip's own in the pauses, 4 dB less", line)
        louder, line = noises_under(self.voice, self.noises, noises_db=6)
        self.assertAlmostEqual(db(louder - self.voice, out - self.voice), 6, delta=.05)
        self.assertIn("pauses +6 dB", line)

    def test_never_louder_than_below_the_speech(self):
        voice, _ = talk(np.random.default_rng(3), floor=.03)
        said = M.loudness(voice * M.curve(M.speech(voice), voice.shape[1]))
        for noises in (self.noises, self.steps(.9, .00001)):
            self.assertLess(M.loudness(noises_under(voice, noises, lower_under_voice=0)[0] - voice), said - M.UNDER + .3)
        self.assertIn("to fit the voice", noises_under(voice, self.steps(.9, .00001))[1])

    def test_nothing_to_compare_with(self):
        words = sentence(np.random.default_rng(2), words=16)
        never_stops = np.stack([words, words]).astype(np.float32)
        silent, _ = talk(np.random.default_rng(3), floor=0)
        for voice in (never_stops, silent):
            self.assertIn("to fit the voice", noises_under(voice, self.noises)[1])
        for voice in (np.zeros_like(self.noises), None):
            self.assertIn("to a usual loudness", noises_under(voice, self.noises)[1])
        dead = scene(self.rng, 6, floor=.0003)                          # between the two limits: a room, but not lower than LOWEST
        self.assertTrue(M.SILENT < self.levels(dead)[0] < M.LOWEST)
        self.assertAlmostEqual(self.levels(noises_under(dead, self.noises)[0] - dead)[0], M.LOWEST, delta=.5)

    def test_voice_is_unchanged(self):
        stereo = np.stack([self.voice[0], self.voice[1] * .5])
        silent = np.zeros((2, RATE), np.float32)
        for noises in (None, silent):
            self.assertTrue(np.array_equal(noises_under(stereo, noises)[0], stereo))
        noises = self.noises.copy()
        noises[:, round(.4 * RATE):] = 0
        self.assertTrue(np.array_equal(part(noises_under(stereo, noises)[0], .4, 9), part(stereo, .4, 9)))

    def test_only_the_speech(self):
        out = noises_under(self.voice, None, keep_from_voice=M.SPEECH)[0]
        self.assertTrue(np.array_equal(part(out, *self.one), part(self.voice, *self.one)))
        self.assertFalse(part(out, self.one[1] + .7, self.two[0] - .45).any())
        self.assertLess(np.abs(np.diff(M.curve(M.speech(self.voice), self.voice.shape[1]))).max(), .001)
        self.assertFalse(noises_under(scene(self.rng, 2, [(1, step(self.rng))]), None, keep_from_voice=M.SPEECH)[0].any())

    def test_never_above_one(self):
        loud = self.voice / np.abs(self.voice).max()
        for voice in (loud, loud * 3, np.sign(loud), self.voice, np.zeros_like(loud)):
            for level in (0, 24, 60):
                out, _ = noises_under(voice, self.noises * 5, noises_db=level, lower_under_voice=0)
                self.assertTrue(np.isfinite(out).all())
                self.assertLessEqual(np.abs(out).max(), 1)
        out = noises_under(loud, self.noises, noises_db=24)[0]
        voice = part(loud, *self.one)
        self.assertGreater(np.corrcoef(part(out, *self.one)[0], voice[0])[0, 1], .7)     # the noises give way, not the voice

    def test_one_peak_leaves_the_rest_of_the_voice(self):
        voice = self.voice.copy()
        i = round((self.one[0] + .4) * RATE)
        voice[:, i] = 1.6
        out = noises_under(voice, None)[0]
        near = round(.012 * RATE)
        self.assertLessEqual(np.abs(out).max(), 1)
        self.assertGreater(out[0, i], .95)
        self.assertTrue(np.array_equal(out[:, :i - near], voice[:, :i - near]) and np.array_equal(out[:, i + near:], voice[:, i + near:]))
        self.assertEqual(voice[0, i], np.float32(1.6))                  # the given sound is not touched
        self.assertLessEqual(np.abs(noises_under(voice, self.noises, noises_db=24)[0]).max(), 1)

    def test_nobody_speaks(self):
        for voice in (None, np.zeros_like(self.noises)):
            out, line = noises_under(voice, self.noises, lower_under_voice=20)
            self.assertAlmostEqual(M.loudness(out), M.ALONE, delta=.1)
            self.assertAlmostEqual(db(part(out, 0, 1), part(out, 2, 3)), db(part(self.noises, 0, 1), part(self.noises, 2, 3)), places=3)
            self.assertIn("Nobody speaks", line)

    def test_shorter_noises_fade_and_are_not_repeated(self):
        out = noises_under(self.voice, self.noises[:, :RATE])[0] - self.voice
        self.assertEqual(out.shape, self.voice.shape)
        self.assertFalse(out[:, RATE:].any())
        self.assertLess(rms(part(out, .98, 1)), .15 * rms(part(out, .6, .75)))

    def test_time(self):
        voice, noises = np.tile(self.voice, 12)[:, :30 * RATE], np.tile(self.noises, 12)[:, :30 * RATE]
        start = time.perf_counter()
        noises_under(voice, noises, noises_db=12)
        print(f"30 s of sound in {time.perf_counter() - start:.2f} s")      # only said: a busy PC takes any time


def true_peak(wave, rate=RATE):
    return 20 * np.log10(true_peaks(wave, rate, 50).max())


def tune(seconds, beat=.5, seed=1):
    """A made-up tune with a beat: bass, chords and a hat"""
    rng, x = np.random.default_rng(seed), np.zeros(round(seconds * RATE))
    for i, at in enumerate(np.arange(0, seconds, beat)):
        n = min(round(beat * RATE), x.size - round(at * RATE))
        t = np.arange(n) / RATE
        base = 110 * 2 ** ([0, 3, 5, 7][i // 2 % 4] / 12)
        x[round(at * RATE):][:n] += np.exp(-t * 4) * (np.sin(2 * np.pi * base * t) + .4 * np.sin(4 * np.pi * base * t) + .3 * np.sin(5 * np.pi * base * t)) + .2 * np.exp(-t * 60) * rng.standard_normal(n)
    return np.stack([x, .8 * x]).astype(np.float32) * .3


class MusicTests(unittest.TestCase):
    def setUp(self):
        self.voice, (self.one, self.two) = talk(np.random.default_rng(3), floor=0)
        self.pad = 3 * RATE                                          # a long pause between two sentences
        cut = round((self.one[1] + .3) * RATE)
        self.voice = np.concatenate((self.voice[:, :cut], np.zeros((2, self.pad), np.float32), self.voice[:, cut:]), 1)
        self.two = tuple(x + 3 for x in self.two)
        self.music = np.stack([.2 * np.random.default_rng(1).standard_normal(self.voice.shape[1])] * 2).astype(np.float32)

    def test_music_goes_down_and_comes_back_softly(self):
        under = M.mix(self.voice, self.music, fade_in=0., fade_out=0.)[0] - self.voice
        flat = M.mix(self.voice, self.music, lower_under_voice=0., fade_in=0., fade_out=0.)[0] - self.voice
        words, pause = (self.one[0] + .1, self.one[1] - .1), (self.one[1] + 1.4, self.two[0] - .8)
        self.assertAlmostEqual(db(part(under, *words), part(flat, *words)), -10, delta=.05)
        self.assertAlmostEqual(db(part(under, *pause), part(flat, *pause)), 0, delta=.05)
        change = np.diff([db(under[:, a:a + 441], flat[:, a:a + 441]) for a in range(0, under.shape[1] - 441, 441)])
        self.assertLess(np.abs(change).max(), .5)                    # dB in a hundredth of a second
        said = M.loudness(self.voice * M.curve(M.speech(self.voice), self.voice.shape[1]))
        self.assertAlmostEqual(M.loudness(flat), said - M.UNDER, delta=.3)

    def test_a_breath_does_not_bring_the_music_back(self):
        way = M.curve([(1, 2), (3.5, 4)], 6 * RATE, *M.WAYS[M.MUSIC], M.HOLD)
        self.assertEqual(way[RATE:4 * RATE].min(), 1)
        self.assertEqual(M.curve([(1, 2), (5, 6)], 7 * RATE, *M.WAYS[M.MUSIC], M.HOLD)[round(3.5 * RATE)], 0)

    def test_fades_cut_and_start(self):
        silent = np.zeros((2, 6 * RATE), np.float32)
        out = M.mix(silent, self.music[:, :1].repeat(9 * RATE, 1) * 0 + .1 * np.sin(np.arange(9 * RATE) / 20).astype(np.float32), start=1.)[0]
        self.assertEqual(out.shape, silent.shape)
        self.assertFalse(out[:, :RATE].any())
        self.assertLess(np.abs(out[:, RATE:RATE + 200]).max(), .01)
        self.assertLess(np.abs(out[:, -200:]).max(), .01)
        self.assertGreater(rms(part(out, 1.4, 4.4)), 5 * rms(part(out, 5.8, 6)))
        for start in (6., 100.):
            out, line = M.mix(self.voice, self.music, start=start + 9)
            self.assertTrue(np.array_equal(out, self.voice))
            self.assertIn("after the end of the clip", line)

    @staticmethod
    def beat(x):
        """1: all rises of the level lie on one beat of half a second"""
        rises = np.maximum(np.diff((x[0, :x.shape[1] // 441 * 441] ** 2).reshape(-1, 441).mean(1)), 0)
        return np.abs(np.exp(2j * np.pi * np.arange(rises.size) / 50) @ rises) / rises.sum()

    def test_a_tune_is_repeated_on_its_beat_without_a_click(self):
        for seconds in (4., 4.3, 7.77):
            some = tune(seconds)
            some = np.concatenate((np.zeros((2, 2000), np.float32), some, np.zeros((2, 5000), np.float32)), 1)      # the silence that MP3 puts around it
            out, times = M.repeated(some, 30 * RATE)
            self.assertEqual((out.shape[1], out.dtype), (30 * RATE, np.float32))
            self.assertGreater(times, 3)
            self.assertLess(np.abs(np.diff(out)).max(), 1.2 * np.abs(np.diff(some)).max())
            loud = [rms(out[:, a:a + RATE]) for a in range(0, 29 * RATE, RATE // 2)]
            self.assertLess(max(loud) / min(loud), 1.5, seconds)
            self.assertGreater(self.beat(out), .85 * self.beat(some), seconds)      # every beat is still half a second after the last one

    def test_a_loop_of_whole_bars_goes_round_as_it_is(self):
        some = tune(8.)
        out, times = M.repeated(some, 20 * RATE)
        self.assertEqual(times, 3)
        self.assertTrue(np.array_equal(out[:, 9 * RATE:16 * RATE], some[:, RATE:]))
        self.assertLess(np.abs(np.diff(out)).max(), 1.2 * np.abs(np.diff(some)).max())

    def test_short_and_even_sounds_are_repeated_too(self):
        for n in (1, 10, 441, 5000, RATE):
            out, times = M.repeated(np.full((2, n), .1, np.float32), 2 * RATE)
            self.assertEqual(out.shape, (2, 2 * RATE), n)
            self.assertAlmostEqual(float(out.min()), .1, delta=.002)
            self.assertAlmostEqual(float(out.max()), .1, delta=.002)

    def test_a_voice_is_in_front(self):
        rain = scene(np.random.default_rng(4), self.voice.shape[1] / RATE, floor=.1)
        out, line = M.mix(rain, self.voice, M.VOICE)
        self.assertIn("Somebody speaks", line)
        gain = db(part(out, *self.one), part(self.voice, *self.one))
        ground = part(out - self.voice * 10 ** (gain / 20), self.one[0] + .2, self.one[1] - .2)
        pause = part(out, self.one[1] + 1.2, self.two[0] - .8)
        self.assertGreater(db(part(out, *self.one), pause), 3)
        self.assertLess(rms(pause), rms(rain))
        self.assertGreater(rms(pause), 2 * rms(ground) * .5)
        short = M.mix(rain, self.voice[:, :round(self.one[1] * RATE)], M.VOICE)[0]
        self.assertFalse(np.array_equal(part(short, 0, 1), part(rain, 0, 1)))
        whisper = np.zeros_like(rain)
        whisper[:, RATE:2 * RATE] = .05 * np.random.default_rng(1).standard_normal(RATE)
        self.assertIn("Somebody speaks: 1.0 to 2.0 s", M.mix(rain, whisper, M.VOICE)[1])

    def test_loudness_of_the_whole(self):
        for name, clip in {"voice": self.voice, "shouting": np.clip(self.voice * 8, -1, 1), "quiet": self.voice * .1, "silent": self.voice * 0}.items():
            for kind in M.KINDS:
                out, line = M.mix(clip, self.music if kind != M.VOICE else self.voice, kind, lufs=-14.)
                now = M.loudness(out)
                print(f"{name} + {kind}: {now:.2f} LUFS, true peak {true_peak(out):.2f} dB. {line}")
                self.assertLess(now, -13.8)
                self.assertGreater(now, -17)
                self.assertLess(true_peak(out), -1.4)

    def test_no_whole_louder_than_it_can_be(self):
        near_silence = scene(np.random.default_rng(1), 3, floor=.0002)
        out, now = to_loudness(near_silence, RATE)
        self.assertAlmostEqual(db(out, near_silence), 24, delta=.1)
        self.assertEqual(to_loudness(np.zeros((2, 100), np.float32), RATE)[1], None)
        clicks = np.zeros((2, 3 * RATE), np.float32)
        clicks[:, ::RATE // 10] = .5
        self.assertLess(true_peak(to_loudness(clicks, RATE)[0]), -1.4)
        for rate in (8000, 48000, 96000):
            tone = .02 * np.sin(np.arange(3 * rate) * 2 * np.pi * 500 / rate).astype(np.float32)[None]
            self.assertAlmostEqual(to_loudness(tone, rate)[1], -14, delta=.1)


class NodeTests(unittest.TestCase):
    def setUp(self):
        self.node = mix_sound_node.MAGI2HomeMixSound()
        self.rng = np.random.default_rng(5)

    def make(self, clip, add, **k):
        """The sounds. As in the tests above: noises, and the clip keeps its loudness"""
        return self.node.make(clip, add, **{"added_is": [M.NOISES], "loudness": [0.], "if_shorter": [M.ONCE], "lower_under_voice": [4.], **k})[1]

    def test_inputs(self):
        inputs = self.node.INPUT_TYPES()
        self.assertEqual([*inputs["required"], *inputs["optional"]], ["video", "add", "added_is", "volume_db", "lower_under_voice", "start", "if_shorter", "fade_in", "fade_out", "keep_from_clip", "loudness"])
        self.assertTrue(all(x[1]["advanced"] for x in inputs["optional"].values()))
        self.assertIs(mix_sound_node.NODE_CLASS_MAPPINGS["MAGI2HomeMixSound"], type(self.node))

    def test_rates_channels_and_lengths(self):
        for rate in (8000, 16000, 22050, 32000, 44100, 48000, 96000):
            for channels in (1, 2, 6):
                voice, noises = (.1 * self.rng.standard_normal((channels, round(s * rate))) for s in (1.3, 2.1))
                for a, b in ((audio(voice, rate), audio(noises)), (audio(noises), audio(voice, rate))):
                    out, = self.make([a], [b])
                    self.assertEqual((out["sample_rate"], out["waveform"].dtype), (44100, torch.float32))
                    self.assertEqual(out["waveform"].shape[:2], (1, 2))
                    self.assertAlmostEqual(out["waveform"].shape[2] / 44100, a["waveform"].shape[2] / a["sample_rate"], delta=1 / 44100)
        mono = audio(.1 * self.rng.standard_normal((1, RATE)))
        out = self.make([mono], [None])[0]["waveform"][0]
        self.assertTrue(torch.equal(out[0], out[1]) and torch.equal(out[0], mono["waveform"][0, 0]))

    def test_lists_and_batches(self):
        voices = [audio(.1 * self.rng.standard_normal((2, n))) for n in (30000, 40000, 50000)]
        noises = [audio(.1 * self.rng.standard_normal((2, 45000))) for _ in range(3)]
        alone = [self.make([a], [b])[0]["waveform"] for a, b in zip(voices, noises)]
        batch = audio(torch.cat([x["waveform"] for x in noises]))
        for some in (noises, [batch]):
            for one, other in zip(self.make(voices, some), alone):
                self.assertTrue(torch.equal(one["waveform"], other))
        self.assertEqual([x["waveform"].shape[2] for x in self.make(voices, noises[:1])], [30000, 40000, 50000])
        self.assertEqual(len(self.make(voices[:1], [batch])), 3)
        louder = self.make(voices[:2], noises[:2], volume_db=[0., -20.])
        self.assertTrue(torch.equal(louder[0]["waveform"], alone[0]) and not torch.equal(louder[1]["waveform"], alone[1]))

    def said(self, voices, noises):
        lines = []
        with patch.object(mix_sound_node, "_say", lambda node: lines.append):
            self.node.make(voices, noises)
        return lines[0].split("\n")

    def test_uneven_lists_are_said(self):
        one = audio(.1 * self.rng.standard_normal((2, 5000)))
        for a, b, words in ((3, 2, "3 clips, 2 added sounds: the last sound is used again."), (2, 3, "2 clips, 3 added sounds: the last clip is used again."),
                            (3, 1, "The same added sound for all 3 clips."), (1, 3, "The same clip for all 3 added sounds.")):
            lines = self.said([one] * a, [one] * b)
            self.assertEqual((lines[0], len(lines)), (words, 4))
            self.assertTrue(lines[-1].startswith("Clip 3: "))
        self.assertEqual(len(self.said([one] * 2, [one] * 2)), 2)
        self.assertEqual(len(self.said([one] * 2, [None])), 2)

    def test_empty_lists_have_a_plain_message(self):
        one = audio(.1 * self.rng.standard_normal((2, 5000)))
        for voices, noises, name in (([], [one], "video"), ([one], [], "add"), ([], [], "video")):
            with self.assertRaisesRegex(ValueError, f"Nothing arrived at '{name}'"):
                self.node.make(voices, noises)

    def test_missing_empty_and_broken(self):
        some, empty = audio(.1 * self.rng.standard_normal((2, RATE))), audio(np.zeros((2, 0)))
        for nothing in (None, empty):
            self.assertTrue(torch.equal(self.make([some], [nothing])[0]["waveform"], some["waveform"]))
            self.assertEqual(self.make([nothing], [some])[0]["waveform"].shape, some["waveform"].shape)
            with self.assertRaisesRegex(ValueError, "empty"):
                self.make([nothing], [nothing])
        for n in (1, 2, 100, 600):
            out = self.make([audio(np.full((1, n), .1))], [audio(np.full((1, n), .1))])[0]["waveform"]
            self.assertTrue(out.shape == (1, 2, n) and torch.isfinite(out).all())
        broken = some["waveform"].clone()
        broken[0, :, :3] = torch.tensor([float("nan"), float("inf"), -float("inf")])
        self.assertTrue(torch.isfinite(self.make([audio(broken)], [audio(broken)])[0]["waveform"]).all())

    def test_the_given_sounds_stay_as_they_are(self):
        a, b = (audio(self.rng.standard_normal((2, RATE))) for _ in range(2))
        before = a["waveform"].clone(), b["waveform"].clone()
        self.make([a], [b], keep_from_clip=[M.SPEECH])
        self.assertTrue(torch.equal(a["waveform"], before[0]) and torch.equal(b["waveform"], before[1]))


def videos(comfy):
    """The pictures stay as they are, bit for bit; the sound is the new one, as long as the pictures"""
    import asyncio
    import os
    import tempfile
    from fractions import Fraction
    del sys.modules["comfy_execution"], sys.modules[comfy_mark.__name__]
    sys.path.insert(0, comfy)
    os.chdir(comfy)
    sys.argv = ["main.py"]
    from comfy.cli_args import args
    args.cpu = True
    import av
    import execution
    import folder_paths
    import nodes
    from comfy_api.latest import InputImpl, Types
    from comfy_execution.graph_utils import ExecutionBlocker
    assert asyncio.run(nodes.load_custom_node(package.__path__[0])), "the nodes did not load"
    Node = nodes.NODE_CLASS_MAPPINGS["MAGI2HomeMixSound"]
    folder = tempfile.mkdtemp()
    folder_paths.set_temp_directory(folder)
    voice, times = talk(np.random.default_rng(3))
    count = round(voice.shape[1] / RATE * 12.5)
    images = torch.rand(1, 12, 20, 3).repeat(count, 1, 1, 1) * torch.linspace(.2, 1, count)[:, None, None, None]
    images = torch.nn.functional.interpolate(images.movedim(-1, 1), (192, 320), mode="bilinear").movedim(1, -1)
    made = lambda sound: InputImpl.VideoFromComponents(Types.VideoComponents(images=images, audio=sound, frame_rate=Fraction(25, 2)))

    def pictures(path):
        with av.open(path) as box:
            return [(f.to_ndarray(), f.time) for f in box.decode(video=0)]

    def run(clip, more, **k):
        result = asyncio.run(execution._async_map_node_over_list("test", "1", Node(), {"video": clip, "add": more, **{n: [v] for n, v in k.items()}}, "make"))[0]
        return result
    music = audio(tune(3.3), 44100)
    for rate in (None, 48000, 44100, 22050):
        sound = None if rate is None else {"waveform": torch.from_numpy(scipy.signal.resample_poly(voice, rate // 50, 882, axis=1).astype(np.float32))[None, :1 if rate == 22050 else 2], "sample_rate": rate}
        path = os.path.join(folder, f"clip_{rate}.mp4")
        made(sound).save_to(path)
        (video,), (heard,) = run([InputImpl.VideoFromFile(path)], [music])
        new, a, b = video.get_stream_source(), pictures(path), pictures(video.get_stream_source())
        assert len(a) == len(b) == count and all(np.array_equal(x, y) and abs(s - t) < 1e-3 for (x, s), (y, t) in zip(a, b)), rate
        assert heard["waveform"].shape == (1, 2, round(count / 12.5 * RATE)), heard["waveform"].shape
        coded = InputImpl.VideoFromFile(new).get_components().audio
        wave = coded["waveform"][0].numpy()
        assert coded["sample_rate"] == RATE and abs(wave.shape[1] / RATE - count / 12.5) < .03, wave.shape
        print(f"clip at {rate}: {M.loudness(wave):.2f} LUFS, true peak {true_peak(wave):.2f} dB in the MP4")
        assert abs(M.loudness(wave) + 14) < .3 and true_peak(wave) < -1
    (video,), (heard,) = run([made(audio(voice))], [music])          # straight from Create Video: not coded at all
    assert torch.equal(video.get_components().images, images) and torch.equal(video.get_components().audio["waveform"], heard["waveform"])
    part = InputImpl.VideoFromFile(os.path.join(folder, "clip_44100.mp4"), start_time=1., duration=2.)       # cut by ComfyUI
    (video,), (heard,) = run([part], [music])
    assert len(pictures(video.get_stream_source())) == 25 and heard["waveform"].shape[2] == 2 * RATE
    several, sounds = run([made(audio(voice)), InputImpl.VideoFromFile(path)], [music])
    assert len(several) == len(sounds) == 2
    (nothing,), (heard,) = run([audio(voice)], [music])
    assert isinstance(nothing, ExecutionBlocker) and "Connect a video" in nothing.message and heard["waveform"].shape[2] == voice.shape[1]
    print("videos: ok")


if __name__ == "__main__":
    comfy = sys.argv.pop(1) if len(sys.argv) > 1 else None
    done = unittest.main(exit=False).result
    if comfy and done.wasSuccessful():
        videos(comfy)
    sys.exit(not done.wasSuccessful())
