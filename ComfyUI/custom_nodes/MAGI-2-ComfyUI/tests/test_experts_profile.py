"""Experts profiles: the levels, the strength, and what they do to the hidden values."""

import json

import pytest
import torch

from backend import paths
from backend import experts_profile as sp

HEADS, EXPERTS, NEURONS = 2, 8, 32


def recorded(tmp_path):
    """A file in which the first half of the neurons works more in the style."""
    recorder = sp.ProfileRecorder([0, 1])
    work = torch.ones(HEADS, 2, EXPERTS, NEURONS)
    work[:, 1, :, : NEURONS // 2] = 20.0
    recorder.work[2] = work
    return recorder.save(tmp_path / "x.safetensors", {"style": "x"})


def test_levels_survive_packing():
    for n in (3, 4, 5):
        levels = torch.randint(0, sp.LEVELS, (n, 7, 11), dtype=torch.uint8)
        assert torch.equal(sp.unpack_levels(sp.pack_levels(levels), levels.shape), levels)


def test_neutral_neurons_keep_their_strength():
    for strength in (-2.0, 0.5, 1.0, 2.0):
        gain = sp.gains(strength)
        assert gain[sp.LEVELS // 2] == 1
        assert torch.equal(gain.sort(descending=strength < 0).values, gain)
    assert torch.equal(sp.gains(0.0), torch.ones(sp.LEVELS))


def sum_of_experts(hid, tokens, weights, total):
    """What the experts give a token, with a W_down that keeps every neuron and every expert apart."""
    out = torch.zeros(total, hid.shape[0] // total * hid.shape[1])
    for row, token in enumerate(tokens.tolist()):
        place = (tokens[:row] == token).sum() * hid.shape[1]
        out[token, place : place + hid.shape[1]] = hid[row] * weights[row]
    return out


def test_every_token_keeps_its_energy_and_experts_share_it(tmp_path):
    """Also in a scene unlike the ones the profile was made from: more or less energy damaged fine texture."""
    style = sp.ExpertsProfile(recorded(tmp_path), 1.0)
    style.begin_layer(2, "cpu", EXPERTS, NEURONS)
    style._levels = torch.full_like(style._levels, sp.LEVELS // 2)
    style._levels[:, 1] = sp.LEVELS - 1  # an expert of the style as a whole
    style._levels[:, 2, ::2] = 0
    total, tokens = 6, torch.arange(6).repeat(3)
    hid, weights = torch.randn(18, NEURONS), torch.rand(18) + 0.1
    old, before = hid.clone(), sum_of_experts(hid, tokens, weights, total)
    for part, first in ((slice(0, 10), 0), (slice(10, 18), 1)):  # in two parts, like the experts of a big model
        counts = [6, 4] if first == 0 else [2, 6]
        style.hidden(hid[part], 1, first, counts, tokens[part], weights[part], None, pictures=4, total=total)
    out = sum_of_experts(hid, tokens, weights, total)
    style.finish(out, 1)
    torch.testing.assert_close(out.norm(dim=1), before.norm(dim=1))
    assert torch.equal(out[4:], before[4:])  # sound and text
    share = lambda x: x[:4, NEURONS : 2 * NEURONS].norm(dim=1) / x[:4].norm(dim=1)
    assert (share(out) > share(before) * 1.05).all()
    assert torch.equal(hid[:4], old[:4])  # neutral neurons
    assert not style._energy


def test_one_clip_and_several_clips_agree(tmp_path):
    from types import SimpleNamespace

    from backend.w4a8_ops import StreamingMagi2Wrapper

    total, width, top_k = 9, 5, 2
    torch.manual_seed(0)
    ids, probs = torch.randint(0, EXPERTS, (HEADS, total, top_k)), torch.rand(HEADS, total, top_k)
    x, down = torch.randn(HEADS, total, NEURONS), torch.randn(EXPERTS, NEURONS, width)
    moe = SimpleNamespace(head_start=0, top_k=top_k, num_experts=EXPERTS, d_expert=NEURONS)
    me = SimpleNamespace(profile=sp.ExpertsProfile(recorded(tmp_path), 1.0), _step_idx=0, device="cpu", _cur_v_len=6,
                         _clip_pictures=[6, 6], _change=None)

    def head(h, clip):
        order = torch.argsort(ids[h].flatten(), stable=True)
        hid = x[h][order // top_k].clone()
        if me._change is not None:
            me._change(hid, h, order, ids[h], probs[h], None, clip)
        rows = torch.einsum("rn,rnd->rd", hid, down[ids[h].flatten()[order]]) * probs[h].flatten()[order, None]
        return torch.zeros(total, width).index_add_(0, order // top_k, rows)

    one = lambda: torch.stack([head(h, None) for h in range(HEADS)], 1)
    plain = one()
    single = StreamingMagi2Wrapper._with_profile(me, one, 2, moe)()

    def several(li, moe, markers, clips, *_):
        for h in range(HEADS):
            for b, clip in enumerate(clips):
                clip[h] = head(h, b)

    clips = [torch.zeros(HEADS, total, width) for _ in range(2)]
    StreamingMagi2Wrapper._with_profile(me, several, 2, moe)(2, moe, {}, clips, None, None)
    for clip in clips:
        torch.testing.assert_close(clip.transpose(0, 1), single)
    assert torch.equal(single[6:], plain[6:])
    assert not torch.allclose(single[:6], plain[:6], rtol=0.05)


def test_only_the_picture_changes(tmp_path):
    style = sp.ExpertsProfile(recorded(tmp_path), 1.0)
    style.begin_layer(2, "cpu", EXPERTS, NEURONS)
    hid = torch.ones(6, NEURONS)
    tokens = torch.tensor([0, 5, 1, 2, 6, 3])  # 0..3 are the picture
    style.hidden(hid, 1, 4, [2, 0, 3, 1], tokens, torch.ones(6), None, pictures=4, total=7)
    assert torch.equal(hid[[1, 4]], torch.ones(2, NEURONS))
    picture = hid[[0, 2, 3, 5]]
    assert (picture[:, : NEURONS // 2] == 1).all() and (picture[:, NEURONS // 2 :] < 1).all()


@pytest.mark.parametrize("rows_at_a_time", [2, 1000])
def test_recorder_measures_each_neuron(monkeypatch, rows_at_a_time):
    monkeypatch.setattr(sp, "ROWS", rows_at_a_time)
    torch.manual_seed(0)
    recorder = sp.ProfileRecorder([0, 1])
    want = torch.zeros(HEADS, 2, EXPERTS, NEURONS)
    group = torch.tensor([0, 0, 1, 1])
    recorder.begin_layer(2, "cpu", EXPERTS, NEURONS, heads=HEADS)
    for head in range(HEADS):
        for first in (0, 4):
            counts, tokens = [2, 0, 3, 1], torch.tensor([0, 5, 1, 2, 4, 3])
            hid, weights, down = torch.randn(6, NEURONS), torch.rand(6), torch.randn(4, 16, NEURONS)
            before = hid.clone()
            recorder.hidden(hid, head, first, counts, tokens, weights, down, pictures=4, group=group)
            assert torch.equal(hid, before)
            for row, expert in enumerate([0, 0, 2, 2, 2, 3]):
                if tokens[row] < 4:
                    want[head, group[tokens[row]], first + expert] += (hid[row] * weights[row]).square() * down[expert].square().sum(0)
    recorder.end_layer()
    assert torch.allclose(recorder.work[2], want, rtol=1e-4)


def test_groups_follow_the_joined_clips():
    rows = [(0, 0, 2), (1, 0, 3), (0, 2, 4), (1, 3, 4)]  # the picture of both clips, then their sound
    assert sp.picture_groups([5, 8, 0], rows, [0, 1], "cpu").tolist() == [0, 0, 1, 1, 1]
    assert sp.picture_groups([3, 1, 0], None, [1], "cpu").tolist() == [1, 1, 1]


def test_wrong_models_and_files_are_refused(tmp_path):
    style = sp.ExpertsProfile(recorded(tmp_path), 1.0)
    with pytest.raises(ValueError, match="neurons removed"):
        style.begin_layer(2, "cpu", EXPERTS, NEURONS - 1)
    with pytest.raises(ValueError, match="nothing for layer"):
        style.begin_layer(3, "cpu", EXPERTS, NEURONS)
    from safetensors.torch import save_file

    save_file({"a": torch.zeros(1)}, str(tmp_path / "lora.safetensors"), metadata={"info": json.dumps({})})
    with pytest.raises(ValueError, match="not a MAGI-2 experts profile"):
        sp.ExpertsProfile(tmp_path / "lora.safetensors", 1.0)


def test_a_new_file_stays_in_its_folder(monkeypatch, tmp_path):
    monkeypatch.setattr(paths, "_folder_roots", lambda _: [tmp_path])
    assert paths.new_profile_path("../../my anime.safetensors").parent == tmp_path
    assert paths.new_profile_path("anime").name == "anime.safetensors"
    with pytest.raises(ValueError):
        paths.new_profile_path(" .. ")


def test_scenes_from_the_field_and_from_a_file(tmp_path):
    assert sp.read_scenes("a fox\nin snow\n---\n\na city\n---\n") == ["a fox in snow", "a city"]
    assert sp.read_scenes("a fox\n\na city\n") == ["a fox", "a city"]
    file = tmp_path / "my scenes.txt"
    file.write_bytes("\ufeffum c\u00e3o\r\n---\r\numa rua\r\n".encode())  # saved by Notepad on Windows
    assert sp.read_scenes("not used", f'"{file}"') == ["um c\u00e3o", "uma rua"]
    with pytest.raises(FileNotFoundError):
        sp.read_scenes("", str(tmp_path / "none.txt"))
    with pytest.raises(ValueError, match="must be a .txt"):
        sp.read_scenes("", str(tmp_path / "secret.json"))


def test_the_list_shows_only_experts_profiles(monkeypatch, tmp_path):
    from safetensors.torch import save_file

    monkeypatch.setattr(paths, "_folder_roots", lambda _: [tmp_path])
    recorded(tmp_path)
    save_file({"a": torch.zeros(1)}, str(tmp_path / "other.safetensors"), metadata={"format": "magi2_routing_embedding_v2"})
    (tmp_path / "broken.safetensors").write_bytes(b"123")
    assert paths.choices_for("experts_profile") == ["x.safetensors"]


def test_what_was_learned_is_told_after_every_layer():
    recorder, told = sp.ProfileRecorder([0, 1]), []
    recorder.on_layer = told.append
    recorder.begin_layer(2, "cpu", EXPERTS, NEURONS, heads=HEADS)
    hid = torch.ones(2, NEURONS)
    hid[0, NEURONS // 2 :] = hid[1, : NEURONS // 2] = 0.05  # each clip uses its own half of the neurons
    for head in range(HEADS):
        recorder.hidden(hid, head, 0, [2] + [0] * (EXPERTS - 1), torch.tensor([0, 1]), torch.ones(2), torch.ones(EXPERTS, 4, NEURONS), pictures=2,
                        group=torch.tensor([0, 1]))
    recorder.end_layer()
    assert told[0]["layer"] == 2 and told[0]["style"] > 0.4 and told[0]["other"] > 0.4


def test_a_stopped_video_is_not_continued_with_another_style(tmp_path):
    from backend import pipeline

    def path(profile):
        return pipeline._make_checkpoint_path(tmp_path, 640, 352, 1.0, 12.5, 8, 1, 1, [torch.zeros(2, 4)], None, "Off (Exact)",
                                              checkpoint_dir=tmp_path, profile=profile)

    file = recorded(tmp_path)
    labels = ["", sp.ExpertsProfile(file, 1.0).label, sp.ExpertsProfile(file, 0.5).label]
    assert len({path(label) for label in labels}) == 3
    assert path(labels[1]) == path(sp.ExpertsProfile(file, 1.0).label)


def router_model(folder, ids, file="a.safetensors"):
    from safetensors.torch import save_file

    folder.mkdir(exist_ok=True)
    save_file({f"block.layers.{li + 2}.mlp.moe_mlp.router.weight": torch.cat([one.flatten(0, 1), torch.ones(one.shape[0] * one.shape[1], 4)], 1)
               for li, one in enumerate(ids)}, str(folder / file))
    return folder


def test_the_order_is_found_for_any_model(tmp_path):
    from safetensors.torch import load_file

    torch.manual_seed(0)
    ids = load_file(str(sp.IDS_FILE))["ids"].float()
    assert ids.shape == (36, 16, 256, sp.COLUMNS)
    same = router_model(tmp_path / "same", ids)
    assert sp.expert_order(same) is None and sp.expert_order(same / "a.safetensors") is None  # a folder or one file
    noisy = ids * (1 + 0.01 * torch.randn_like(ids))  # a router that was trained further
    assert sp.expert_order(router_model(tmp_path / "noisy", noisy)) is None

    want = torch.stack([torch.stack([torch.randperm(256) for _ in range(16)]) for _ in range(36)])
    for name, places in (("moved", want), ("fewer", want[..., :200])):
        order = sp.expert_order(router_model(tmp_path / name, noisy.gather(2, places[..., None].expand(-1, -1, -1, sp.COLUMNS))))
        assert all(torch.equal(order[li + 2], places[li]) for li in range(36)), name

    with pytest.raises(ValueError, match="not those of MAGI-2"):
        sp.expert_order(router_model(tmp_path / "other", torch.randn_like(ids) * 0.001))
    with pytest.raises(ValueError, match="no router"):
        (tmp_path / "empty").mkdir()
        sp.expert_order(tmp_path / "empty")


def test_a_profile_follows_experts_that_moved(monkeypatch, tmp_path):
    monkeypatch.setattr(sp, "ORIGINAL_EXPERTS", EXPERTS)
    order = {2: torch.stack([torch.randperm(EXPERTS) for _ in range(HEADS)])}
    work = torch.rand(HEADS, 2, EXPERTS, NEURONS) + 0.01
    files = []
    for name, moved in (("original", None), ("moved", order)):
        recorder = sp.ProfileRecorder([0, 1])
        recorder.order = moved
        recorder.work[2] = work if moved is None else torch.stack([one[:, places] for one, places in zip(work, order[2])])
        files.append(recorder.save(tmp_path / f"{name}.safetensors", {}))
    first, second = (sp.ExpertsProfile(file, 1.0) for file in files)
    assert torch.equal(first.data["levels.2"], second.data["levels.2"])  # the same file from both models
    first.begin_layer(2, "cpu", EXPERTS, NEURONS)
    for places in (order[2], order[2][:, :5]):  # moved, and with three experts less
        second.order = {2: places}
        second.begin_layer(2, "cpu", places.shape[1], NEURONS)
        for head in range(HEADS):
            assert torch.equal(second._levels[head], first._levels[head][places[head]])


def test_only_some_steps(tmp_path):
    file = recorded(tmp_path)
    assert all(sp.ExpertsProfile(file, 1.0).works_in(step) for step in range(50))
    part = sp.ExpertsProfile(file, 1.0, first_step=2, last_step=4)
    assert [part.works_in(step) for step in range(6)] == [False, True, True, True, False, False]
    assert part.label != sp.ExpertsProfile(file, 1.0).label


def test_the_sampler_finds_everything_it_asks_of_a_profile(tmp_path):
    """The same code samples with a profile and while one is made: both need what it uses without ``getattr``."""
    import ast
    from pathlib import Path

    from backend import pipeline

    tree = ast.parse(Path(pipeline.__file__).read_text(encoding="utf-8"))
    asked = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "profile"}
    assert "summary" in asked
    for profile in (sp.ExpertsProfile(recorded(tmp_path), 1.0), sp.ProfileRecorder([0, 1])):
        assert not [name for name in asked if not hasattr(profile, name)]
        assert profile.summary()


def test_router_without_file_mapping(tmp_path, monkeypatch):
    from safetensors.torch import save_file
    from backend import pread_safetensors

    path = tmp_path / "model.safetensors"
    weights = torch.randn(16, 32)
    save_file({f"block.layers.2.{sp.ROUTER}": weights}, str(path))

    def fail_mapping(*args, **kwargs):
        raise OSError(1455, "paging file too small")

    monkeypatch.setattr(pread_safetensors.mmap, "mmap", fail_mapping)
    # Exercise the Windows seek/readinto fallback even on Linux.
    monkeypatch.delattr(pread_safetensors.os, "pread", raising=False)
    monkeypatch.delattr(pread_safetensors.os, "preadv", raising=False)
    layers, read = sp._router_weights(path)
    assert layers == [2]
    assert torch.equal(read(2), weights[:, :sp.COLUMNS])
