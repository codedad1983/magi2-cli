"""Frame timing at common input rates and early validation of video files."""
import unittest
from unittest.mock import Mock

from backend.references import append_video_reference, sample_frame_indices


class ReferenceTimingTests(unittest.TestCase):
    def test_constant_rate_matches_ffmpeg_fps_filter(self):
        # First ten frames from FFmpeg's fps=12.5 filter on a numbered clip.
        for rate, expected in (
            (12.5, list(range(10))),
            (24, [0, 2, 4, 6, 8, 10, 12, 14, 16, 18]),
            (25, list(range(0, 20, 2))),
            (30, [1, 3, 5, 8, 10, 13, 15, 17, 20, 22]),
            (60, [2, 7, 11, 16, 21, 26, 31, 35, 40, 45]),
        ):
            with self.subTest(rate=rate):
                indices = sample_frame_indices(round(2 * rate), rate, 12.5)
                self.assertEqual(len(indices), 25)
                self.assertEqual(indices[:10], expected)
        # Exact half rounds upward, including at the end of the clip.
        self.assertEqual(len(sample_frame_indices(75, 25, 12.5)), 38)

    def test_long_video_rejected_before_full_decode(self):
        video = Mock()
        video.get_duration.return_value = 120.0
        with self.assertRaisesRegex(ValueError, "Trim"):
            append_video_reference(video=video)
        video.get_components.assert_not_called()
