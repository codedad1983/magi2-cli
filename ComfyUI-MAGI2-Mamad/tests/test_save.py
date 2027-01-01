"""Run python tests/test_save.py with FFmpeg and ffprobe. All pictures and sound are synthetic."""
import importlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine import film, save


def probe(movie):
    info = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", movie]))
    return info["streams"], info["format"]["tags"]


class Save(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.images = torch.rand(6, 39, 61, 3)
        self.audio = {"waveform": torch.zeros(1, 2, 44100), "sample_rate": 44100}
        self.meta = {"prompt": {"1": {"inputs": {"seed": 1}}}, "workflow": {"nodes": [], "extra": "#;=\\é\n" * 25000}}

    def test_formats(self):
        for codec, name in zip(save.CODECS, ["h264", "hevc", "prores"]):
            with self.subTest(codec=codec):
                path, _ = save.save(self.root, self.images, 12.5, self.audio, codec=codec, ten_bit=True,
                                    sound="lossless", metadata=self.meta)
                (video, audio), tags = probe(path)
                self.assertEqual(video["codec_name"], name)
                self.assertEqual(video["pix_fmt"], "yuv422p10le" if name == "prores" else "yuv420p10le")
                self.assertEqual((video["width"], video["height"], video["nb_frames"], video["avg_frame_rate"]), (62, 40, "6", "25/2"))
                self.assertEqual((audio["codec_name"], audio["channels"], audio["bits_per_raw_sample"]), ("alac", 2, "24"))
                self.assertAlmostEqual(float(audio["duration"]), 6 / 12.5, places=4)
                for key in self.meta:
                    self.assertEqual(json.loads(tags[key]), self.meta[key])

    def test_discord(self):
        images = torch.rand(64, 320, 480, 3, generator=torch.Generator().manual_seed(11))
        tried = {}
        encode = save._encode

        def measure(command, pictures, deep, trial, limit, interrupt):
            self.assertFalse(trial.exists())
            result = encode(command, pictures, deep, trial, limit, interrupt)
            tried[int(command[-1])] = trial.stat().st_size
            return result

        with patch.object(save, "_encode", measure):
            path, details = save.save(self.root, images, 12.5, self.audio, codec="ProRes", sound="lossless",
                                      fits_discord=True, metadata=self.meta)
        (video, audio), tags = probe(path)
        self.assertEqual((video["codec_name"], video["pix_fmt"], video["nb_frames"], audio["codec_name"]), ("h264", "yuv420p", "64", "aac"))
        self.assertEqual(json.loads(tags["workflow"]), self.meta["workflow"])
        chosen = min(k for k, size in tried.items() if size <= 10_000_000)
        self.assertGreater(tried[chosen - 1], 10_000_000)
        self.assertEqual(path.stat().st_size, tried[chosen])
        self.assertIn(f"CRF {chosen} ", details)
        print(details, tried)

    def test_no_room(self):
        with patch.object(save, "DISCORD", 128):
            path, details = save.save(self.root, self.images, 25, fits_discord=True)
        self.assertGreater(path.stat().st_size, 128)
        self.assertIn("CRF 18 ", details)
        self.assertIn("too large for Discord", details)
        self.assertEqual(list(self.root.iterdir()), [path])

    def test_many_channels(self):
        path, details = save.save(self.root, self.images, 25, dict(waveform=torch.zeros(2, 6, 44100), sample_rate=44100))
        self.assertEqual(probe(path)[0][1]["channels"], 2)
        self.assertIn("6 channels mixed down to stereo", details)
        self.assertIn("the first of 2 sounds", details)

    def test_paths_and_stop(self):
        for prefix, name in (("", "MAGI-2"), ("..", "MAGI-2"), ("../escape", "_escape"), ("/bad", "_bad"), (r"..\bad", "_bad"), ("x:y", "x_y"), ("$(bad)", "__bad_"), ("a;b", "a_b"),
                             ("CON.txt", "_CON.txt"), ("a\0b\nc", "a_b_c"), ("My clip 1.2", "My clip 1.2"), ("\u96ea" * 100, "\u96ea" * 66)):
            path, _ = save.save(self.root, self.images, 25, filename_prefix=prefix)
            self.assertEqual((path.parent, path.name), (self.root.resolve(), f"{name}_00001.mp4"))
            path.unlink()
        def stop():
            raise InterruptedError()
        with self.assertRaises(InterruptedError):
            save.save(self.root, self.images, 25, interrupt=stop)
        self.assertFalse(list(self.root.iterdir()))
        first = self.root / "MAGI-2_00001.mp4"
        first.write_bytes(b"keep")
        path, _ = save.save(self.root, self.images, 25)
        self.assertEqual(path.name, "MAGI-2_00002.mp4")
        self.assertEqual(first.read_bytes(), b"keep")

    def test_goes_on(self):
        """A codec that FFmpeg refuses, and a PC without FFmpeg: the clip is saved all the same."""
        real, tried = save._encode, []
        def picky(command, *rest):
            tried.append(command)
            if "libx265" in command:
                raise save.Refused("Unknown encoder 'libx265'")
            return real(command, *rest)
        with patch.object(save, "_encode", picky):
            path, says = save.save(self.root, self.images, 25, codec="H.265", ten_bit=True)
        self.assertTrue(says.startswith("H.264 ") and says.endswith("H.265 with 10 bit did not work here"), says)
        self.assertEqual(len(tried), 2)
        self.assertTrue(path.stat().st_size)
        sound = {"waveform": torch.zeros(1, 1, 48000), "sample_rate": 48000}
        def none():
            raise save.NoFFmpeg("none")
        with patch.object(save, "ffmpeg", none):
            path, says = save.save(self.root, self.images[:, :-1, :-1], 25, audio=sound, codec="ProRes", metadata=lambda: self.meta)
        self.assertIn("without FFmpeg", says)
        streams, tags = probe(path)
        self.assertEqual(sorted(s["codec_name"] for s in streams), ["aac", "h264"])
        for key in self.meta:
            self.assertIn(key, tags)
        self.assertEqual([p.name for p in self.root.iterdir() if not p.is_file()], [])
        with patch.object(save, "_encode", side_effect=RuntimeError(save.FULL.format(self.root))), self.assertRaisesRegex(RuntimeError, "is full"):
            save.save(self.root, self.images, 25, codec="H.265")

    def test_kept_frames_in_another_depth(self):
        """Frames kept for a codec with 10 bits, when one with 8 takes its place: the same picture, not half of its bytes."""
        smooth = torch.linspace(0, 1, 6 * 40 * 64 * 3).reshape(6, 40, 64, 3)
        later = SimpleNamespace(shape=smooth.shape, pieces=lambda deep: [film.numbers(smooth, deep)])
        for kept, wanted in ((True, False), (False, True), (True, True), (False, False)):
            some = list(save._pixels(film.Kept(later, kept), wanted))
            right = film.numbers(smooth, wanted)
            self.assertEqual({x.dtype for x in some}, {right.dtype})
            self.assertLessEqual(abs(torch.tensor([x.tolist() for x in some]) - torch.tensor(right.tolist())).max().item(), 1 if not wanted else 130)
        real = save._encode
        def picky(command, *rest):
            if "libx265" in command:
                raise save.Refused("Unknown encoder 'libx265'")
            return real(command, *rest)
        def seen(path):
            raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
            return torch.frombuffer(bytearray(raw), dtype=torch.uint8).reshape(6, 40, 64, 3).float() / 255
        with patch.object(save, "_encode", picky):
            path, says = save.save(self.root, film.Kept(later, True), 25, codec="H.265", ten_bit=True)
        self.assertIn("did not work here", says)
        self.assertLess((seen(path) - smooth).abs().mean().item(), .02)
        def none():
            raise save.NoFFmpeg("none")
        with patch.object(save, "ffmpeg", none):
            path, says = save.save(self.root, film.Kept(later, True), 25, codec="ProRes")
        self.assertLess((seen(path) - smooth).abs().mean().item(), .02)

    def test_node_and_privacy(self):
        # Stand in for ComfyUI's node loader, output path and metadata preference.
        args = SimpleNamespace(disable_metadata=False)
        modules = {"save_test": SimpleNamespace(__path__=[sys.path[0]], __spec__=None),
                   "folder_paths": SimpleNamespace(get_output_directory=lambda: str(self.root)),
                   "comfy.cli_args": SimpleNamespace(args=args),
                   "comfy.model_management": SimpleNamespace(throw_exception_if_processing_interrupted=lambda: None)}
        with patch.dict(sys.modules, modules):
            node = importlib.import_module("save_test.save_node").MAGI2HomeSaveClip()
            for keep, args.disable_metadata in ((False, False), (True, True), (True, False)):
                result = node.save(self.images, 25, "H.264", "high", False, "test", False, "AAC", keep,
                                   graph=self.meta["prompt"], extra=self.meta)
                streams, tags = probe(self.root / result["ui"]["images"][0]["filename"])
                self.assertEqual(len(streams), 1)
                for key in self.meta:
                    self.assertEqual(key in tags, keep and not args.disable_metadata)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
