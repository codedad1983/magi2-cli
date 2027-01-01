"""A clip whose decoding fails is saved, and comes back as it was."""
import tempfile
import unittest
import unittest.mock
from pathlib import Path

import torch

from backend import saved_clip


class SavedClipTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        patch = unittest.mock.patch.object(saved_clip, "folder", lambda: Path(temp.name))
        patch.start()
        self.addCleanup(patch.stop)
        self.samples = {"video_lat": torch.randn(4, 2, 3), "video_lats": [torch.randn(4, 2, 3)], "fps": 12.5,
                        "model_path": Path("/models/x"), "code_dir": None, "guide_audio": {"waveform": torch.ones(2), "sample_rate": 44100}}

    def test_error_saves_the_clip(self):
        with self.assertRaisesRegex(RuntimeError, "not lost"):
            with saved_clip.rescue(self.samples):
                raise ValueError("no memory")
        back = saved_clip.load(saved_clip.names()[0])
        self.assertTrue(torch.equal(back["video_lats"][0], self.samples["video_lats"][0]))
        self.assertEqual((back["fps"], back["model_path"], back["code_dir"]), (12.5, Path("/models/x"), None))
        self.assertEqual(back["guide_audio"]["sample_rate"], 44100)

    def test_success_and_stop_save_nothing(self):
        with saved_clip.rescue(self.samples):
            pass
        stop = type("InterruptProcessingException", (Exception,), {})
        with self.assertRaises(stop):
            with saved_clip.rescue(self.samples):
                raise stop()
        self.assertEqual(saved_clip.names(), [])


if __name__ == "__main__":
    unittest.main()
