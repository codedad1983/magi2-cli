"""CLI parsing for R2V references, LoRA specs, guide audio loader and audio-path adapter."""

from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cli_alisson import _build_parser, parse_lora_specs  # noqa: E402


class InteractiveCliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="tmp_cli_", dir=str(Path(__file__).resolve().parent)))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_reference_flags_keep_command_line_order(self):
        p = _build_parser()
        args = p.parse_args([
            "--prompt", "p", "--output", "o.mp4",
            "--ref-image", "first.png",
            "--ref-video", "clip.mp4",
            "--ref-video-audio", "clip2.mp4", "voice.wav",
            "--ref-image", "second.jpg",
            "--ref-audio", "music.wav",
        ])
        refs = args.references
        self.assertEqual([r["kind"] for r in refs], ["image", "video", "video_audio", "image", "audio"])
        self.assertEqual(refs[0]["path"], "first.png")
        self.assertEqual(refs[1], {"kind": "video", "path": "clip.mp4", "include_audio": True})
        self.assertEqual(refs[2], {"kind": "video_audio", "video": "clip2.mp4", "audio": "voice.wav"})
        self.assertEqual(refs[4]["path"], "music.wav")
        self.assertIsNone(args.image)

    def test_image_is_optional_when_r2v_refs_exist(self):
        p = _build_parser()
        args = p.parse_args(["--prompt", "p", "--output", "o.mp4", "--ref-image", "a.png"])
        self.assertIsNone(args.image)
        self.assertEqual(len(args.references), 1)
        args2 = p.parse_args(["--prompt", "p", "--output", "o.mp4", "--image", "f.png", "--ref-image", "a.png"])
        self.assertEqual(args2.image, "f.png")
        self.assertEqual(len(args2.references), 1)

    def test_lora_flags_and_spec_parser(self):
        p = _build_parser()
        lora1 = self.tmp / "dmd2_v3.safetensors"
        lora2 = self.tmp / "style.safetensors"
        lora1.write_bytes(b"x")
        lora2.write_bytes(b"x")
        args = p.parse_args([
            "--prompt", "p", "--output", "o.mp4", "--ref-image", "a.png",
            "--lora", str(lora1), "0.8", "auto", "1", "0",
            "--lora", str(lora2),
        ])
        specs = parse_lora_specs(args.loras_raw)
        self.assertEqual(len(specs), 2)
        self.assertEqual(specs[0]["path"], str(lora1.resolve()))
        self.assertEqual(specs[0]["strength"], 0.8)
        self.assertEqual(specs[0]["skip_layers"], "auto")
        self.assertEqual(specs[0]["first_step"], 1)
        self.assertEqual(specs[0]["last_step"], 0)
        self.assertEqual(specs[1]["strength"], 1.0)
        self.assertEqual(specs[1]["skip_layers"], "auto")

    def test_lora_filename_resolves_under_model_root(self):
        model_root = self.tmp / "models" / "magi-2"
        lora = model_root / "magi2_dmd2_v3_4-6step_WIP_g0042.safetensors"
        lora.parent.mkdir(parents=True, exist_ok=True)
        lora.write_bytes(b"x")
        specs = parse_lora_specs([[lora.name, "0.9"]], model_root=model_root)
        self.assertEqual(specs[0]["path"], str(lora.resolve()))
        self.assertEqual(specs[0]["strength"], 0.9)
        nested = model_root / "loras" / "style.safetensors"
        nested.parent.mkdir(parents=True, exist_ok=True)
        nested.write_bytes(b"x")
        self.assertEqual(parse_lora_specs([[nested.name]], model_root=model_root)[0]["path"], str(nested.resolve()))

    def test_lora_spec_validation(self):
        lora = self.tmp / "l.safetensors"
        lora.write_bytes(b"x")
        with self.assertRaises(ValueError):
            parse_lora_specs([[str(self.tmp / "missing.safetensors")]])
        with self.assertRaises(ValueError):
            parse_lora_specs([[str(lora), "1.0", "0,40"]])
        with self.assertRaises(ValueError):
            parse_lora_specs([[str(lora), "nan"]])
        with self.assertRaises(ValueError):
            parse_lora_specs([[str(lora), "1.0", "auto", "5", "3"]])
        good = parse_lora_specs([[str(lora), "-0.5", "0,1,38-39", "2", "8"]])
        self.assertEqual(good[0]["skip_layers"], "0,1,38-39")
        self.assertEqual(good[0]["first_step"], 2)
        self.assertEqual(good[0]["last_step"], 8)

    def test_guide_audio_loader_resamples_to_44k_stereo(self):
        import numpy as np
        import soundfile as sf

        from cli_alisson import load_guide_audio_file

        path = self.tmp / "guide48k.wav"
        sr = 48000
        t = np.arange(int(sr * 0.25), dtype=np.float32) / sr
        wav = np.stack([0.1 * np.sin(2 * np.pi * 440 * t), 0.1 * np.sin(2 * np.pi * 220 * t)], axis=1).astype(np.float32)
        sf.write(str(path), wav, sr, subtype="PCM_16")
        guide = load_guide_audio_file(path)
        self.assertEqual(guide["sample_rate"], 44100)
        shape = tuple(guide["waveform"].shape)
        self.assertEqual(shape[0], 1)
        self.assertEqual(shape[1], 2)
        self.assertAlmostEqual(shape[2], int(0.25 * 44100), delta=4)
        self.assertTrue(bool(np.isfinite(guide["waveform"].numpy()).all()))

    def test_compat_leaves_streaming_wrapper_untouched(self):
        import cli_alisson as cli
        import compat

        if str(cli.UPSTREAM_DIR) not in sys.path:
            sys.path.insert(0, str(cli.UPSTREAM_DIR))
        from backend import pipeline, w4a8_ops

        compat.install_compat()
        cls = w4a8_ops.StreamingMagi2Wrapper
        self.assertFalse(getattr(cls, "_magi2_cli_tier_patched", False))
        self.assertIs(pipeline.StreamingMagi2Wrapper, cls)

    def test_audio_path_adapter_only_wraps_pyt_file(self):
        import cli_alisson as cli

        ear = self.tmp / "ear_vae_44k.pyt"
        ear.write_bytes(b"x")
        ad = cli.as_audio_path(ear)
        self.assertIsInstance(ad, cli.AudioFileAdapter)
        self.assertFalse(ad.is_file())  # upstream keeps the adapter as audio_dir
        self.assertEqual(str(ad), str(ear.resolve()))
        self.assertIsInstance(cli.as_audio_path(self.tmp), Path)
        self.assertIsInstance(cli.as_audio_path(self.tmp / "missing.pyt"), Path)
        self.assertIsNone(cli.as_audio_path(None))

    def test_all_clis_accept_prompt_file_lora_and_guide_audio(self):
        import cli_alisson
        import cli_atomic
        import cli_feihou
        import cli_mamad

        lora = self.tmp / "l.safetensors"
        lora.write_bytes(b"x")
        prompt_file = self.tmp / "prompt.txt"
        prompt_file.write_text("a fox", encoding="utf-8")
        common = ["--prompt-file", str(prompt_file), "--output", "o.mp4",
                  "--lora", str(lora), "0.7", "--guide-audio", str(self.tmp / "g.wav")]
        a = cli_alisson._build_parser().parse_args(common)
        self.assertEqual(a.prompt_file, str(prompt_file))
        self.assertEqual(a.guide_audio, str(self.tmp / "g.wav"))
        self.assertEqual(parse_lora_specs(a.loras_raw)[0]["strength"], 0.7)
        for mod in (cli_atomic, cli_feihou, cli_mamad):
            args = mod._build_parser().parse_args(common)
            self.assertEqual(args.prompt_file, str(prompt_file))
            self.assertEqual(args.guide_audio, str(self.tmp / "g.wav"))
            self.assertEqual(args.loras_raw, [[str(lora), "0.7"]])
            self.assertIsNone(args.prompt)
            specs = parse_lora_specs(args.loras_raw)
            self.assertEqual(specs[0]["strength"], 0.7)

    def test_unsupported_guide_audio_is_warned_and_ignored(self):
        import contextlib
        import io

        import cli_atomic
        import cli_feihou

        for mod in (cli_atomic, cli_feihou):
            args = mod._build_parser().parse_args(
                ["--prompt", "p", "--output", "o.mp4", "--guide-audio", "g.wav"]
            )
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                mod._validate_args(args)
            self.assertIsNone(args.guide_audio)
            self.assertIn("告警", err.getvalue())
            self.assertIn("--guide-audio", err.getvalue())

    def test_feihou_video_audio_pair_is_split_with_warning(self):
        import contextlib
        import io

        import cli_feihou

        v = self.tmp / "v.mp4"
        a = self.tmp / "a.wav"
        v.write_bytes(b"x")
        a.write_bytes(b"x")
        args = cli_feihou._build_parser().parse_args(
            ["--prompt", "p", "--output", "o.mp4", "--ref-video-audio", str(v), str(a)]
        )
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            cfg = cli_feihou._validate_args(args)
        self.assertIn("--ref-video-audio", err.getvalue())
        self.assertEqual([e["kind"] for e in cfg["references"]], ["video", "audio"])
        self.assertEqual(cfg["references"][0]["path"], str(v))
        self.assertFalse(cfg["references"][0]["include_audio"])
        self.assertEqual(cfg["references"][1]["path"], str(a))

    def test_ignored_backend_options_warn_only_when_given(self):
        import contextlib
        import io

        import cli_alisson
        import cli_mamad

        img = self.tmp / "f.png"
        img.write_bytes(b"x")
        args = cli_alisson._build_parser().parse_args(
            ["--image", str(img), "--prompt", "p", "--output", "o.mp4", "--quality", "best"]
        )
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            cli_alisson._validate_args(args)
        self.assertIn("--quality", err.getvalue())
        self.assertIn("不受支持", err.getvalue())

        args = cli_alisson._build_parser().parse_args(
            ["--image", str(img), "--prompt", "p", "--output", "o.mp4"]
        )
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            cli_alisson._validate_args(args)
        self.assertEqual(err.getvalue(), "")

        # Mamad supports --quality/--bits, so no warning for those values.
        args = cli_mamad._build_parser().parse_args(
            ["--prompt", "p", "--output", "o.mp4", "--quality", "fast", "--bits", "2"]
        )
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            cli_mamad._validate_args(args)
        self.assertEqual(err.getvalue(), "")


    def test_model_option_aliases_and_path_fallback(self):
        import common
        import cli_alisson

        args = cli_alisson._build_parser().parse_args([
            "--prompt", "p", "--output", "o.mp4",
            "--model", "m.safetensors",
            "--qwen-tokenizer", "tok",
            "--vae", "w.safetensors",
            "--audio-decoder", "ear.pyt",
            "--model-root", "roots",
        ])
        self.assertEqual(args.main_model, "m.safetensors")
        self.assertEqual(args.tokenizer, "tok")
        self.assertEqual(args.wan_vae, "w.safetensors")
        self.assertEqual(args.ear_vae, "ear.pyt")
        self.assertEqual(args.model_root, "roots")
        paths = common.resolve_model_paths(args, cli_alisson.DEFAULTS)
        self.assertEqual(paths["main_model"], "m.safetensors")
        self.assertEqual(paths["tokenizer"], "tok")
        self.assertEqual(paths["qwen"], str(cli_alisson.DEFAULTS["qwen"]))
        self.assertEqual(paths["turbo_vae"], str(cli_alisson.DEFAULTS["turbo_vae"]))

    def test_each_cli_warns_for_its_unsupported_options(self):
        import contextlib
        import io

        import cli_alisson
        import cli_atomic
        import cli_feihou
        import cli_mamad

        img = self.tmp / "f.png"
        img.write_bytes(b"x")
        cases = [
            (cli_alisson, ["--image", str(img), "--prompt", "p", "--output", "o.mp4", "--tier-mode", "x"], "--tier-mode"),
            (cli_atomic, ["--prompt", "p", "--output", "o.mp4", "--quality", "best"], "--quality"),
            (cli_feihou, ["--prompt", "p", "--output", "o.mp4", "--tile-size", "256"], "--tile-size"),
            (cli_mamad, ["--prompt", "p", "--output", "o.mp4", "--tier-mode", "x"], "--tier-mode"),
        ]
        for mod, argv, option in cases:
            args = mod._build_parser().parse_args(argv)
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                mod._validate_args(args)
            self.assertIn(option, err.getvalue(), mod.__name__)
            self.assertIn("不受支持", err.getvalue(), mod.__name__)
            self.assertIn("已忽略", err.getvalue(), mod.__name__)


    def test_model_option_aliases_and_path_fallback(self):
        import common
        import cli_alisson

        args = cli_alisson._build_parser().parse_args([
            "--prompt", "p", "--output", "o.mp4",
            "--model", "m.safetensors",
            "--qwen-tokenizer", "tok",
            "--vae", "w.safetensors",
            "--audio-decoder", "ear.pyt",
            "--model-root", "roots",
        ])
        self.assertEqual(args.main_model, "m.safetensors")
        self.assertEqual(args.tokenizer, "tok")
        self.assertEqual(args.wan_vae, "w.safetensors")
        self.assertEqual(args.ear_vae, "ear.pyt")
        self.assertEqual(args.model_root, "roots")
        paths = common.resolve_model_paths(args, cli_alisson.DEFAULTS)
        self.assertEqual(paths["main_model"], "m.safetensors")
        self.assertEqual(paths["tokenizer"], "tok")
        self.assertEqual(paths["qwen"], str(cli_alisson.DEFAULTS["qwen"]))
        self.assertEqual(paths["turbo_vae"], str(cli_alisson.DEFAULTS["turbo_vae"]))

    def test_each_cli_warns_for_its_unsupported_options(self):
        import contextlib
        import io

        import cli_alisson
        import cli_atomic
        import cli_feihou
        import cli_mamad

        img = self.tmp / "f.png"
        img.write_bytes(b"x")
        cases = [
            (cli_alisson, ["--image", str(img), "--prompt", "p", "--output", "o.mp4", "--tier-mode", "x"], "--tier-mode"),
            (cli_atomic, ["--prompt", "p", "--output", "o.mp4", "--quality", "best"], "--quality"),
            (cli_feihou, ["--prompt", "p", "--output", "o.mp4", "--tile-size", "256"], "--tile-size"),
            (cli_mamad, ["--prompt", "p", "--output", "o.mp4", "--tier-mode", "x"], "--tier-mode"),
        ]
        for mod, argv, option in cases:
            args = mod._build_parser().parse_args(argv)
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                mod._validate_args(args)
            self.assertIn(option, err.getvalue(), mod.__name__)
            self.assertIn("不受支持", err.getvalue(), mod.__name__)
            self.assertIn("已忽略", err.getvalue(), mod.__name__)


    def test_seed_is_random_when_unset_and_explicit_value_is_kept(self):
        import contextlib
        import io

        import cli_alisson
        import common

        img = self.tmp / "f.png"
        img.write_bytes(b"x")
        parser = cli_alisson._build_parser()
        args = parser.parse_args(["--image", str(img), "--prompt", "p", "--output", "o.mp4"])
        self.assertIsNone(args.seed)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            common.resolve_common_args(args)
        self.assertIsInstance(args.seed, int)
        self.assertTrue(0 <= args.seed < 2 ** 31)
        self.assertIn(str(args.seed), out.getvalue())

        args = parser.parse_args(["--image", str(img), "--prompt", "p", "--output", "o.mp4", "--seed", "123"])
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            common.resolve_common_args(args)
        self.assertEqual(args.seed, 123)
        self.assertEqual(out.getvalue(), "")

    def test_attention_modes_are_unified_and_strict(self):
        import contextlib
        import io

        import cli_alisson
        import cli_atomic
        import cli_feihou
        import cli_mamad
        import common

        self.assertEqual(common.canonical_attention_backend("comfy_kitchen"), "ComfyKitchen")
        self.assertEqual(common.canonical_attention_backend("Kitchen Attention"), "ComfyKitchen")
        self.assertEqual(common.canonical_attention_backend("kitchen (8-bit)"), "ComfyKitchen")
        self.assertEqual(common.canonical_attention_backend("Default"), "Default")
        self.assertEqual(common.canonical_attention_backend("Spark"), "Spark")
        self.assertEqual(common.canonical_attention_backend("Mamad Attention"), "Mamad")
        self.assertEqual(common.canonical_attention_backend("mamad"), "Mamad")
        with self.assertRaises(ValueError):
            common.canonical_attention_backend("Similar")
        for mod in (cli_alisson, cli_atomic, cli_feihou, cli_mamad):
            args = mod._build_parser().parse_args(["--prompt", "p", "--output", "o.mp4"])
            self.assertEqual(args.attention_backend, "Default", mod.__name__)

        # Both upstream Mamad modes (Alisson's exact CUDA INT8 attention and Mamad's Mamad-Attn) share one name.
        self.assertEqual(cli_alisson.ATTENTION_MODES["Mamad"], "Mamad Attention")
        self.assertEqual(cli_mamad.ATTENTION_MODES["Mamad"], "mamad")
        self.assertEqual(cli_feihou.ATTENTION_MODES["Default"], "pytorch attention")
        self.assertEqual(cli_mamad.ATTENTION_MODES["Default"], "full")

        args = cli_atomic._build_parser().parse_args(
            ["--prompt", "p", "--output", "o.mp4", "--attention-backend", "Spark"])
        with contextlib.redirect_stdout(io.StringIO()):
            cli_atomic._validate_args(args)
        self.assertEqual(args.attention_backend, "Spark")

        # Unsupported modes raise instead of silently falling back.
        cases = ((cli_alisson, "Similar"), (cli_atomic, "ComfyKitchen"), (cli_atomic, "Mamad"),
                 (cli_feihou, "Spark"), (cli_feihou, "Mamad"), (cli_mamad, "Similar"))
        for mod, mode in cases:
            args = mod._build_parser().parse_args(
                ["--prompt", "p", "--output", "o.mp4", "--attention-backend", mode])
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(ValueError):
                mod._validate_args(args)

    def test_read_prompt_accepts_prompt_or_prompt_file(self):
        import cli_atomic
        import cli_feihou
        import cli_mamad

        prompt_file = self.tmp / "p.txt"
        prompt_file.write_text("  from file\n", encoding="utf-8")
        for mod in (cli_atomic, cli_feihou, cli_mamad):
            self.assertEqual(mod._read_prompt(argparse_ns(prompt="hi")), "hi")
            self.assertEqual(mod._read_prompt(argparse_ns(prompt_file=str(prompt_file))), "from file")
            with self.assertRaises(ValueError):
                mod._read_prompt(argparse_ns(prompt="x", prompt_file=str(prompt_file)))
            with self.assertRaises(ValueError):
                mod._read_prompt(argparse_ns(prompt="   "))


class argparse_ns:
    def __init__(self, **kw):
        self.__dict__.update({"prompt": None, "prompt_file": None, **kw})


if __name__ == "__main__":
    unittest.main()
