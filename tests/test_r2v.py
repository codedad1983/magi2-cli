"""Shared R2V multi-reference flags across all four CLI scripts."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import r2v  # noqa: E402


class R2vSharedTests(unittest.TestCase):
    def test_groups_from_entries_matches_magi2_reference_order(self):
        with tempfile.TemporaryDirectory() as td:
            img = Path(td) / "a.png"
            img.write_bytes(b"x")
            vid = Path(td) / "v.mp4"
            vid.write_bytes(b"x")
            aud = Path(td) / "a.wav"
            aud.write_bytes(b"x")
            entries = [
                {"kind": "image", "path": str(img)},
                {"kind": "video", "path": str(vid), "include_audio": False},
                {"kind": "video_audio", "video": str(vid), "audio": str(aud)},
                {"kind": "audio", "path": str(aud)},
            ]
            spec = r2v.groups_from_entries(entries)
        groups = spec["groups"]
        self.assertEqual(len(groups), 4)
        self.assertEqual(groups[0], {"image_path": str(img.resolve())})
        self.assertEqual(groups[1], {"video_path": str(vid.resolve())})
        self.assertEqual(groups[2], {"video_path": str(vid.resolve()), "audio_path": str(aud.resolve())})
        self.assertEqual(groups[3], {"audio_path": str(aud.resolve())})
        self.assertEqual(r2v.counts(entries), {"images": 1, "videos": 2, "audios": 2})

    def test_chain_spec_passes_keywords_in_cli_order(self):
        calls = []

        def build(prev_refs=None, **kw):
            calls.append((prev_refs, kw))
            return {"groups": list((prev_refs or {"groups": []})["groups"]) + [kw]}

        entries = [
            {"kind": "image", "path": "i.png"},
            {"kind": "video", "path": "v.mp4", "include_audio": True},
            {"kind": "video_audio", "video": "v2.mp4", "audio": "a.wav"},
            {"kind": "audio", "path": "b.wav"},
        ]
        spec = r2v.chain_spec(entries, build)
        self.assertEqual(len(spec["groups"]), 4)
        self.assertEqual(calls[0][1], {"image_path": "i.png"})
        self.assertEqual(calls[1][1], {"video_path": "v.mp4", "include_video_audio": True})
        self.assertEqual(calls[2][1], {"video_path": "v2.mp4", "audio_path": "a.wav", "include_video_audio": False})
        self.assertEqual(calls[3][1], {"audio_path": "b.wav"})
        self.assertIsNone(r2v.chain_spec([], build))

    def test_validate_files_reports_missing(self):
        with self.assertRaises(FileNotFoundError):
            r2v.validate_files([{"kind": "image", "path": str(ROOT / "no-such-file.png")}])

    def test_all_four_clis_accept_the_same_ref_flags(self):
        import cli_alisson
        import cli_atomic
        import cli_feihou
        import cli_mamad

        flags = ["--ref-image", "a.png", "--ref-video", "v.mp4", "--ref-audio", "x.wav"]
        p = cli_alisson.build_parser()
        a = p.parse_args(["generate", "--prompt", "p", "--output", "o.mp4", *flags])
        self.assertEqual([e["kind"] for e in a.references], ["image", "video", "audio"])
        for mod in (cli_atomic, cli_feihou, cli_mamad):
            args = mod.build_parser().parse_args(["--prompt", "p", "--output", "o.mp4", *flags])
            self.assertEqual([e["kind"] for e in args.references], ["image", "video", "audio"])
            self.assertEqual(args.references[1], {"kind": "video", "path": "v.mp4", "include_audio": True})

    def test_collect_applies_no_ref_video_audio(self):
        import cli_atomic

        args = cli_atomic.build_parser().parse_args([
            "--prompt", "p", "--output", "o.mp4",
            "--ref-video", "v.mp4", "--ref-video-audio", "v2.mp4", "a.wav", "--no-ref-video-audio",
        ])
        entries = r2v.collect(args)
        self.assertEqual(entries[0]["include_audio"], False)
        self.assertEqual(entries[1]["kind"], "video_audio")


if __name__ == "__main__":
    unittest.main()
