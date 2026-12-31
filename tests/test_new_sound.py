"""python tests/test_new_sound.py on CPU. Real Clip, noise, positions, Euler loop and sampler setup, synthetic weights and codecs."""
import importlib
import sys
import unittest
from contextlib import nullcontext
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root.parent))
package = importlib.import_module(root.name)
N = importlib.import_module(root.name + ".engine.new_sound")
S = importlib.import_module(root.name + ".engine.steps")
Clip = importlib.import_module(root.name + ".engine.model").Clip
given_parts = importlib.import_module(root.name + ".engine.session").given_parts
NewSound = package.NODE_CLASS_MAPPINGS["MAGI2HomeNewSound"]


def close(a, b):
    assert torch.allclose(a, torch.as_tensor(b, dtype=a.dtype), rtol=1e-4, atol=1e-5), (a, b)


class Encoder:
    latent_channels = 48

    def encode(self, frames):
        self.seen = frames.clone()
        # One visible grey value per picture. Mutate the copy to catch source aliases.
        assert len(frames) % 4 == 1
        z = frames[::4, ::16, ::16, 0].clone()
        frames.zero_()
        return z[None, None].expand(1, 48, -1, -1, -1)


class Session:
    device = "cpu"
    project = staticmethod(lambda t: t)

    def run(self, texts, width, height, seconds, seed, fps, frames, levels, refs, check, progress, **kwargs):
        self.seeds = seed
        self.refs = refs
        frames, _ = given_parts(frames, None, width, height, seconds, fps)
        clips = [Clip(self, text, width, height, seconds, number, fps, frames=frames, refs=refs) for text, number in zip(texts, seed)]
        self.given = torch.cat(list(frames.values()), 1)
        self.calls = 0
        self.reports = []
        self.timing = []
        results = S.sample(self, None, None, clips, levels, after=lambda i, clean: progress(i + 1, len(levels[0]) - 1, clean))
        if self.timing:
            assert self.timing == list(levels[0][:-1])
        return results

    def step(self, clips, states, tv, ta, plan, loader, tick, schedule_level=None):
        if schedule_level is not None:
            self.timing.append(schedule_level)
        assert tv.shape == (clips[0].V,) and not tv.any() and ta > 0
        self.calls += 1
        result = []
        for clip, (video, audio) in zip(clips, states):
            assert torch.equal(self.given, video) and clip.sound is None
            # A deliberately large predicted video change must never reach the next step.
            target = clip.text[0, 0] + .25 * video.mean()
            result.append((torch.full_like(video, 100.), (audio - target) / ta))
        return result


class Sound(unittest.TestCase):
    def setUp(self):
        self.node = NewSound()
        self.session = self.node.home.session = Session()
        self.vae = Encoder()
        self.model = dict(self_test=False, unload_models=False, keep_timings=False)
        self.texts = N.nodes.conditioning([torch.full((2, 5120), x) for x in (.1, .2)])
        self.mm = SimpleNamespace(throw_exception_if_processing_interrupted=lambda: None, get_torch_device=lambda: "cpu", soft_empty_cache=lambda: None)
        bar = SimpleNamespace(update_absolute=lambda done, total: None)
        mods = {
            "comfy": SimpleNamespace(model_management=self.mm),
            "comfy.model_management": self.mm,
            "comfy.utils": SimpleNamespace(ProgressBar=lambda *a, **k: bar),
            "comfy.latent_formats": SimpleNamespace(Wan22=lambda: SimpleNamespace(process_in=lambda z: z * 2)),
            "folder_paths": SimpleNamespace(get_user_directory=lambda: "."),
        }
        def decode(file, stats, sound, device, interrupt):
            return sound[:, :2].T.repeat_interleave(1024, 1)[None]
        for stub in (patch.dict(sys.modules, mods), patch.object(N.nodes, "_part", return_value="ear"),
                     patch.object(N.nodes, "_empty_card", return_value=self.mm), patch.object(N.ear_vae, "decode", decode),
                     patch.object(N.settings, "check_card"), patch.object(N.settings, "name_card"), patch.object(N.settings, "speeds_file", None)):
            stub.start()
            self.addCleanup(stub.stop)

    def test_video(self):
        pictures = torch.linspace(0, 1, 75)[:, None, None, None].expand(-1, 64, 112, 3)
        source = pictures.clone()
        rate = Fraction(30000, 1001)
        video = SimpleNamespace(get_components=lambda: SimpleNamespace(images=source, frame_rate=rate, audio=object()))
        refs = {"ref_audios": [torch.ones(8, 64)], "audio_parents": [-1]}
        tracks, _ = self.node.make(self.model, self.texts, self.vae, video, seed=7, steps=4, fps=1, longest_side=64, ref_latents=refs)
        self.assertEqual(self.session.seeds, [7, 8])
        self.assertEqual(self.session.calls, 4)
        self.assertIs(self.session.refs.audios[0], refs["ref_audios"][0])
        self.assertTrue(torch.equal(pictures, source))
        self.assertEqual(self.vae.seen.shape, (37, 32, 64, 3))
        at = [min(74, int((i + .5) * float(rate) / 12.5)) for i in range(37)]
        close(self.vae.seen[:, 0, 0, 0], pictures[at, 0, 0, 0])
        self.assertEqual(len(tracks), 2)
        for i, track in enumerate(tracks):
            wave = track["waveform"]
            self.assertEqual(track["sample_rate"], 44100)
            self.assertEqual(wave.shape, (1, 2, round(75 * 44100 / rate)))
            close(wave.mean(), .25 * self.session.given.mean() + .1 * (i + 1))

    def test_file(self):
        # The path used by ComfyUI's file-backed VIDEO. Never decode the original audio.
        clip = torch.arange(64, dtype=torch.uint8)[:, None, None, None].expand(-1, 16, 32, 3)
        container = SimpleNamespace(streams=SimpleNamespace(video=[object()]))

        def read(box, stream, track, heard, alpha):
            self.assertIsNone(track)
            self.assertIs(box, container)
            yield from clip.numpy()

        file = SimpleNamespace(get_frame_rate=lambda: 60, get_stream_source=lambda: object(), _decode_frames=read)
        with patch.dict(sys.modules, {"av": SimpleNamespace(open=lambda *args, **kwargs: nullcontext(container))}):
            tracks, _ = self.node.make(self.model, self.texts, self.vae, file, steps=2)
        expected = [min(63, int((i + .5) * 60 / 12.5)) for i in range(len(self.vae.seen))]
        close(self.vae.seen[:, 0, 0, 0], torch.tensor(expected) / 255)
        self.assertEqual(tracks[0]["waveform"].shape[-1], 47040)

    def test_frames(self):
        for count, fps, rate in ((1, 60., 25), (11, 12.5, 12.5), (17, 8., 25), (1001, 25., 25)):
            with self.subTest(count=count):
                images = torch.linspace(0, 1, count)[:, None, None, None].expand(-1, 32, 16, 4).clone()
                before = images.clone()
                tracks, _ = self.node.make(self.model, torch.ones(2, 5120), self.vae, images, steps=2, fps=fps, model_fps=str(rate))
                self.assertEqual(len(tracks), 1)
                self.assertEqual(tracks[0]["waveform"].shape[-1], round(count / fps * 44100))
                self.assertTrue(torch.equal(images, before))
                self.assertEqual(self.vae.seen[-1, 0, 0, 0], images[-1, 0, 0, 0])

    def test_peaks(self):
        loud = torch.tensor([.6, -1.2])[None, :, None].expand(1, 2, 44100)
        quiet = loud.clone() / 2
        quiet[..., 35280:] = 3.  # after the requested 0.8 seconds
        with patch.object(N.ear_vae, "decode", side_effect=[loud, quiet]):
            tracks, report = self.node.make(self.model, self.texts, self.vae, torch.ones(10, 32, 32, 3))
        close(tracks[0]["waveform"], loud[..., :35280] * (.99 / 1.2))
        self.assertTrue(torch.equal(tracks[1]["waveform"], quiet[..., :35280]))
        self.assertIn("Track 1: peak 1.200", report)
        self.assertNotIn("Track 2:", report)
        with patch.object(N.ear_vae, "decode", return_value=torch.full_like(loud, float("nan"))), self.assertRaises(FloatingPointError):
            self.node.make(self.model, self.texts, self.vae, torch.ones(10, 32, 32, 3))

    def test_bad_input_and_cleanup(self):
        for images, fps in ((torch.zeros(0, 32, 32, 3), 25.), (torch.ones(1, 32, 32, 3), 0.)):
            with patch.object(self.node.home, "rest") as rest, self.assertRaises(N.settings.SetupError):
                self.node.make(self.model, self.texts, self.vae, images, fps=fps)
            rest.assert_called_once()
        with patch.object(self.mm, "soft_empty_cache") as clean, patch.object(N.ear_vae, "decode", side_effect=InterruptedError), self.assertRaises(InterruptedError):
            self.node.make(self.model, self.texts, self.vae, torch.ones(10, 32, 32, 3))
        clean.assert_called_once()


if __name__ == "__main__":
    unittest.main()
