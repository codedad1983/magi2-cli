"""Profiles learned from videos or pictures: which files and texts are used, and what is read from them."""

import subprocess

import pytest

from backend.profile_videos import find_videos, length, read_clip


def video(path, seconds=2, size="320x240", color="red"):
    from backend.native.references import FFMPEG

    subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i", f"color={color}:s={size}:d={seconds}:r=25", "-pix_fmt", "yuv420p", str(path)], check=True)


def test_texts_come_from_files_or_the_field(tmp_path):
    for name in ("b.mp4", "a.MP4", "c.mov"):
        (tmp_path / name).write_bytes(b"x")
    (tmp_path / "b.txt").write_text("A dog\nruns.")
    found = find_videos(str(tmp_path), "A man walks.\n---\nA car.")
    assert [(p.name, t) for p, t in found] == [("a.MP4", "A man walks."), ("b.mp4", "A dog runs."), ("c.mov", "A car.")]
    assert [t for _, t in find_videos(f'"{tmp_path}"', default=["1", "2", "3"])] == ["1", "A dog runs.", "3"]
    with pytest.raises(ValueError, match="a.MP4, c.mov"):
        find_videos(str(tmp_path))
    with pytest.raises(ValueError, match="1 descriptions for 2 files"):
        find_videos(str(tmp_path), "A man walks.")


def test_same_names_and_numbers(tmp_path):
    for n in (1, 2, 10):
        (tmp_path / f"{n}.png").write_bytes(b"x")
        (tmp_path / f"{n}.txt").write_text(f"Scene {n}.")
    assert [(p.name, t) for p, t in find_videos(str(tmp_path))] == [(f"{n}.png", f"Scene {n}.") for n in (1, 2, 10)]


def test_a_folder_needs_two_videos(tmp_path):
    with pytest.raises(FileNotFoundError):
        find_videos("")
    (tmp_path / "a.mp4").write_bytes(b"x")
    with pytest.raises(ValueError, match="2 videos or pictures or more"):
        find_videos(str(tmp_path), "one")


@pytest.mark.parametrize("seconds,size", [(2, "320x240"), (0.3, "240x426")])
def test_a_clip_fills_the_picture(tmp_path, seconds, size):
    video(tmp_path / "a.mp4", seconds, size)
    clip = read_clip(tmp_path / "a.mp4", 128, 72, 13)
    assert clip.shape == (13, 72, 128, 3)
    assert clip[..., 0].min() > 200 and clip[..., 1].max() < 60  # no bars, also at the end of a short video


def test_a_broken_video_is_named(tmp_path):
    (tmp_path / "bad.mp4").write_bytes(b"no video")
    with pytest.raises(ValueError, match="bad.mp4"):
        read_clip(tmp_path / "bad.mp4", 128, 72, 13)


def test_a_picture_makes_every_file_one_frame(tmp_path):
    from pathlib import Path

    assert length([Path("a.mp4"), Path("b.MOV")]) == (1.0, 13)
    assert length([Path("a.mp4"), Path("b.PNG")]) == (0.0, 1)
    video(tmp_path / "a.mp4")
    assert read_clip(tmp_path / "a.mp4", 128, 72, 1).shape == (1, 72, 128, 3)


def test_a_picture_is_upright_and_fills_the_frame(tmp_path):
    from PIL import Image

    picture = Image.new("RGB", (100, 40), "red")
    picture.paste("blue", (0, 0, 50, 40))
    exif = Image.Exif()
    exif[0x0112] = 6  # turned a quarter: the left half belongs on top
    picture.save(tmp_path / "a.jpg", exif=exif, quality=95)
    frame = read_clip(tmp_path / "a.jpg", 64, 64, 1)
    assert frame.shape == (1, 64, 64, 3)
    assert frame[0, 2, 32, 2] > 200 and frame[0, -3, 32, 0] > 200
    Image.new("RGBA", (50, 50), (0, 0, 0, 0)).save(tmp_path / "clear.png")
    assert read_clip(tmp_path / "clear.png", 64, 36, 1).min() == 255


def test_a_broken_picture_is_named(tmp_path):
    (tmp_path / "bad.png").write_bytes(b"no picture")
    with pytest.raises(ValueError, match="bad.png"):
        read_clip(tmp_path / "bad.png", 64, 36, 1)


@pytest.mark.parametrize("look", ["", "2D anime, clean lines."])
def test_the_words_of_the_look_go_to_both_sides(tmp_path, monkeypatch, look):
    """The files get the words of `look`, the clips of the other look those of `compare_with`, in pairs and with even noise."""
    import importlib

    from tests.test_example_workflows import _load_pkg

    pkg = _load_pkg()
    nodes = importlib.import_module(f"{pkg.__name__}.nodes")
    part = lambda name: importlib.import_module(f"{pkg.__name__}.backend.{name}")
    texts, runs = [], []
    monkeypatch.setattr(nodes, "resolve_asset", lambda kind, name: tmp_path / kind)
    monkeypatch.setattr(nodes, "find_magi2_code_dir", lambda: tmp_path)
    monkeypatch.setattr(part("paths"), "new_profile_path", lambda name: tmp_path / "p.safetensors")
    monkeypatch.setattr(part("monitor"), "notify", lambda *a, **k: None)
    monkeypatch.setattr(part("pipeline"), "encode_text_batch", lambda encoder, prompts, code: texts.append(prompts) or prompts)
    monkeypatch.setattr(part("profile_videos"), "encode_clips", lambda vae, paths, *a: [p.name for p in paths])

    def sample(self, model, positive, latent, **settings):
        runs.append((model.get("experts_profile"), settings))
        return {"video_lats": [f"made {i}" for i in range(len(positive))]}, "report"

    monkeypatch.setattr(nodes.MAGI2Sampler, "sample", sample)
    monkeypatch.setattr(part("experts_profile").ProfileRecorder, "save", lambda self, path, info: path.write_bytes(b"x"))
    for name, text in (("a", "A man."), ("b", "A dog.")):
        (tmp_path / f"{name}.png").write_bytes(b"x")
        (tmp_path / f"{name}.txt").write_text(text)
    nodes.MAGI2CreateExpertsProfileFromVideos().create({"model_path": "m"}, "auto", "vae", "p", str(tmp_path), "", look, "live-action film.")

    assert texts[0] == ["live-action film. A man.", "live-action film. A dog."]
    expected = ["2D anime, clean lines. A man.", "2D anime, clean lines. A dog."] + texts[0] if look else ["A man.", "A dog."] * 2
    assert texts[1] == expected
    (made_with, _), (recorder, settings) = runs
    assert made_with is None and recorder.groups == [1, 1, 0, 0]
    assert recorder.clean == ["a.png", "b.png", "made 0", "made 1"]
    assert settings["video_shift"] == settings["audio_shift"] == 1.0
