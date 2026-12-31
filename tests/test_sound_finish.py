"""CPU checks using test tones. Run with python tests/test_sound_finish.py."""
import math
import sys
import types
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import scipy.signal                                                  # before the stand-ins: it cannot be loaded twice
import torch

package = types.ModuleType("magi2_sound_test")
package.__path__ = [str(Path(__file__).resolve().parents[1])]
sys.modules[package.__name__] = package
from magi2_sound_test import nodes
from magi2_sound_test.engine import continued, ear_vae, frames, references, settings
from magi2_sound_test.engine.alisson import Own, Samples
from magi2_sound_test.engine.sound_finish import PEAK, finish

RATE = 44100


def tone(hz, seconds=1., amplitude=.1, rate=RATE):
    t = torch.arange(round(seconds * rate), dtype=torch.float64) / rate
    return (amplitude * torch.sin(2 * math.pi * hz * t)).float()


def rms(wave):
    return float(wave.float().square().mean().sqrt())


def change_db(before, after):
    return 20 * math.log10(rms(after) / rms(before))


class SoundFinishTests(unittest.TestCase):
    def test_shelf_response(self):
        for rate in (8000, 44100, 48000):
            mid = min(4500, rate / 5)
            dry = torch.stack([tone(hz, rate=rate) for hz in (150, mid, rate * .42)])[None]
            wet = finish(dry, rate, treble_db=6)
            changes = [change_db(before[rate // 10:], after[rate // 10:]) for before, after in zip(dry[0], wet[0])]
            self.assertLess(changes[0], .08)
            self.assertAlmostEqual(changes[1], 3, places=2)
            self.assertGreater(changes[2], 5.7)

    def test_long_shelf_has_no_boundary_click(self):
        # The same sequence with one call and two calls must give identical samples.
        x = tone(5432.5, 2.25).reshape(1, -1)
        full = finish(x, RATE, 3.)
        tail = finish(x[:, RATE:2 * RATE + 2048], RATE, 3.)
        self.assertTrue(torch.equal(full[:, 2 * RATE - 12:2 * RATE + 2048], tail[:, RATE - 12:]))

    def test_even_loudness(self):
        quiet, loud = tone(750, amplitude=.04), tone(750, amplitude=.65)
        dry = torch.cat((quiet, loud, torch.zeros_like(quiet), quiet))[None, None]
        wet = finish(dry, RATE, even_loudness=True)
        stable = slice(round(.45 * RATE), round(.55 * RATE))
        alone = [x[stable] for x in wet[0, 0].split(RATE)]
        self.assertGreater(change_db(quiet[stable], alone[0]), 3)
        self.assertLess(change_db(loud[stable], alone[1]), -4)
        self.assertTrue(torch.equal(alone[2], torch.zeros_like(alone[2])))
        self.assertTrue(torch.equal(alone[0], alone[3]))
        noise_floor = tone(700, amplitude=1e-4)[None, None]
        self.assertTrue(torch.equal(noise_floor, finish(noise_floor, RATE, even_loudness=True)))

    def test_batch_and_stereo(self):
        left = tone(750, amplitude=.13)
        stereo = torch.stack([left, left * .5])
        dry = torch.stack([stereo, stereo * 4])
        original = dry.clone()
        wet = finish(dry, RATE, 3, True)
        self.assertTrue(torch.equal(wet[:, 1], wet[:, 0] * .5))
        self.assertTrue(torch.equal(wet[1], finish(dry[1:2], RATE, 3, True)[0]))
        self.assertTrue(torch.equal(dry, original))
        self.assertLess(rms(wet[1]) / rms(wet[0]), rms(dry[1]) / rms(dry[0]))

    def test_dtype_shape_silence_and_peak(self):
        high = tone(17000, .2, amplitude=.98)
        altered = high.clone()
        altered[:3] = torch.tensor([float("nan"), float("inf"), -float("inf")])
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            dry = torch.stack([high, altered, torch.zeros_like(high)]).unsqueeze(1).to(dtype)[..., ::2]
            self.assertIs(finish(dry, RATE), dry)
            wet = finish(dry, RATE, 6, True)
            self.assertEqual((wet.shape, wet.dtype, wet.device), (dry.shape, dry.dtype, dry.device))
            self.assertTrue(torch.isfinite(wet).all())
            self.assertLessEqual(float(wet.abs().max()), float(torch.tensor(PEAK, dtype=dtype)) + 1e-7)
            self.assertAlmostEqual(float(finish(dry, RATE, 6).abs().max()), PEAK, places=2)
            self.assertTrue(wet[:2].any() and not wet[2].any())
            self.assertTrue(torch.isfinite(finish(dry[..., :1], RATE, 6, True)).all())
            empty = dry[..., :0]
            self.assertIs(finish(empty, RATE, 6, True), empty)


class DecodeSoundTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        management = types.SimpleNamespace(soft_empty_cache=lambda: None, get_torch_device=lambda: "cpu",
                                           throw_exception_if_processing_interrupted=lambda: None, InterruptProcessingException=RuntimeError)
        latent_formats = types.SimpleNamespace(Wan22=lambda: types.SimpleNamespace(process_out=lambda latent: latent))
        utils = types.SimpleNamespace(ProgressBar=lambda total: None)
        stack.enter_context(patch.dict(sys.modules, {"comfy.latent_formats": latent_formats, "comfy.utils": utils, "comfy.model_management": management}))
        stack.enter_context(patch.object(nodes, "_empty_card", return_value=management))
        stack.enter_context(patch.object(nodes, "_part", return_value="ear_vae.pyt"))
        stack.enter_context(patch.object(ear_vae, "decode", lambda file, wave, sound, device, interrupt=None: wave))
        stack.enter_context(patch.object(frames, "decode", lambda vae, latent, check, progress: (torch.zeros(4 * latent.shape[2] - 3, 16, 16, 3), None)))
        stack.enter_context(patch.object(settings, "free_ram_gb", return_value=100))
        self.decoder = continued.MAGI2HomeDecode()
        self.fps = 12.5
        self.latent = torch.zeros(48, 4, 1, 1)
        self.sound = torch.zeros(52, 64)
        self.wave = tone(10000, 1.2).expand(1, 2, -1)

    def test_workflow_defaults_batch_and_trim(self):
        optional = self.decoder.INPUT_TYPES()["optional"]
        self.assertEqual(list(optional), ["video", "drop_last_frames", "treble_db", "even_loudness", "decoding", "clean_cuts", "tile_size"])
        self.assertEqual(optional["treble_db"][1]["default"], 0)
        self.assertIs(optional["even_loudness"][1]["default"], False)
        clip = Samples.of(self.latent, self.sound, self.fps, self.wave, still=2, lead=1)
        other = Samples.of(self.latent, self.sound, self.fps, self.wave * .5)
        inputs = [clip, other], [object()]
        images, audio, fps = self.decoder.decode(*inputs)
        self.assertEqual(fps, [self.fps, self.fps])
        self.assertEqual([len(x) for x in images], [10, 13])
        expected = self.wave[..., round(RATE / self.fps):round(11 * RATE / self.fps)]
        self.assertTrue(torch.equal(audio[0]["waveform"], expected))
        self.assertEqual(audio[0]["waveform"].data_ptr(), expected.data_ptr())
        for a, b in zip(audio, self.decoder.decode(*inputs, treble_db=(0.,), even_loudness=(False,))[1]):
            self.assertTrue(torch.equal(a["waveform"], b["waveform"]))
        more = self.decoder.decode(*inputs, treble_db=(3.,), even_loudness=(True,))[1]
        self.assertEqual(len(more), 2)
        for before, after in zip(audio, more):
            self.assertEqual(after["sample_rate"], RATE)
            self.assertTrue(torch.equal(after["waveform"], finish(before["waveform"], RATE, 3, True)))
        chosen = self.decoder.decode(*inputs, video=("2",), treble_db=(3.,), even_loudness=(True,))[1]
        self.assertTrue(torch.equal(chosen[0]["waveform"], more[1]["waveform"]))

    def test_guide_audio_and_still(self):
        rate = 48000
        guide = tone(9000, 1.2, rate=rate)[None]
        own = Own(guide, rate, 0, self.sound)
        clip = Samples.of(self.latent, self.sound, self.fps, self.wave, own=own)
        dry = self.decoder.decode([clip], [object()])[1][0]
        self.assertEqual(dry["sample_rate"], rate)
        self.assertTrue(torch.equal(dry["waveform"][0, :1], guide[:, :round(13 / self.fps * rate)]))
        wet = self.decoder.decode([clip], [object()], treble_db=(3.,))[1][0]
        self.assertEqual(wet["sample_rate"], rate)
        self.assertGreater(change_db(dry["waveform"], wet["waveform"]), 2)

        still = Samples.of(self.latent[:, :1], self.sound, self.fps)
        images, audio, fps = self.decoder.decode([still], [object()], treble_db=(6.,), even_loudness=(True,))
        self.assertEqual(len(images[0]), 1)
        self.assertEqual(fps, [self.fps])
        self.assertFalse(audio[0]["waveform"].any())

    def test_continue_protects_the_old_scene(self):
        count = 5
        start = round(count / self.fps * RATE)
        prefix = tone(9000, count / self.fps).expand(2, -1)
        old = continued.Before(prefix, RATE, 0., None, clip=torch.zeros(count, 16, 16, 3), count=count,
                               fps=self.fps, given=1, new=7, model_fps=self.fps, sound=references.Sound(prefix, RATE), match=False)
        clip = Samples.of(self.latent, self.sound, self.fps, self.wave, own=old)
        inputs = [clip], [object()]
        dry = self.decoder.decode(*inputs)[1][0]["waveform"]
        wet = self.decoder.decode(*inputs, treble_db=(6.,), even_loudness=(True,))[1][0]["waveform"]
        self.assertTrue(torch.equal(dry[0, :, :start], prefix))
        self.assertTrue(torch.equal(wet[..., :start + 1], dry[..., :start + 1]))
        self.assertGreater(change_db(dry[..., start + RATE // 10:], wet[..., start + RATE // 10:]), 3)
        raw = self.decoder.decode(*inputs, drop_last_frames=(False,), treble_db=(6.,))[1][0]["waveform"]
        self.assertFalse(torch.equal(raw[..., :start], self.wave[..., :start]))


if __name__ == "__main__":
    unittest.main()
