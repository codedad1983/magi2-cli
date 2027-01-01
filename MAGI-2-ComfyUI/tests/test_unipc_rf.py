import json
from pathlib import Path

import torch

from backend.unipc_rf import NAME, SHIFTED, UniPC2, schedule
from backend.samplers import coupled_audio_sigma, MAGI2_SAMPLERS


def test_examples():
    assert NAME in MAGI2_SAMPLERS
    for path in (Path(__file__).parents[1] / "examples").glob("*.json"):
        graph = json.loads(path.read_text())
        if path.name.startswith("create_experts_profile"):  # its node samples by itself
            continue
        if "nodes" in graph:
            names = [n["widgets_values"][3] for n in graph["nodes"] if n["type"] == "MAGI2Sampler"]
            steps = [n["widgets_values"][2] for n in graph["nodes"] if n["type"] == "MAGI2Sampler"]
        else:
            names = [n["inputs"]["sampler_name"] for n in graph.values() if n["class_type"] == "MAGI2Sampler"]
            steps = [n["inputs"]["steps"] for n in graph.values() if n["class_type"] == "MAGI2Sampler"]
        assert names and all(name == NAME for name in names), path
        assert steps and all(n == 8 for n in steps), path  # LogSNR can cause ghosting with few steps


def test_paired_grid():
    v = schedule(8, 7.)
    a = torch.tensor([coupled_audio_sigma(float(s), 7., 3.)[0] for s in v])
    torch.testing.assert_close(v[[0, 1, 4, 7, 8]], torch.tensor([1., 105/106, .875, 7/22, 0.]))
    torch.testing.assert_close(a, schedule(8, 3.))
    for sigmas in (v, a):
        h = torch.diff(-torch.logit(sigmas[1:-1]))
        torch.testing.assert_close(h, h.mean().expand_as(h))


def test_constant_velocity():
    for n in (1, 2, 4, 6, 8, 16):
        x = torch.tensor([3.])
        solver = UniPC2()
        grid = schedule(n, 7.)
        for s, t in zip(grid, grid[1:]):
            x = solver.advance(x, torch.tensor([2.]), s, t)
        torch.testing.assert_close(x, torch.ones_like(x))
        assert not solver.state


def test_resume(tmp_path):
    from backend.pipeline import _save_step_checkpoint, _load_step_checkpoint

    solvers = [UniPC2() for _ in range(4)]
    xs = [torch.tensor([float(i+1)]) for i in range(4)]
    grid = schedule(8, 7.)
    for s, t in zip(grid[:4], grid[1:]):
        xs = [solver.advance(x, x.sin(), s, t) for solver, x in zip(solvers, xs)]
    path = tmp_path / "resume.pt"
    _save_step_checkpoint(path, 4, xs[::2], xs[1::2], {"steps": 8, "batch_n": 2}, solvers)
    restored = [UniPC2() for _ in solvers]
    step, _, _ = _load_step_checkpoint(path, 8, 2, (1,), (1,), restored, "cpu")
    assert step == 4
    for original, copy, x in zip(solvers, restored, xs):
        assert torch.equal(original.advance(x, x.sin(), grid[4], grid[5]),
                           copy.advance(x, x.sin(), grid[4], grid[5]))


def test_shifted_unipc_training_times():
    from backend.unipc_rf import shifted_pair

    assert SHIFTED in MAGI2_SAMPLERS
    v, a = shifted_pair(4, 7, 3)
    torch.testing.assert_close(v, torch.tensor([1., 21/22, .875, .7, 0.]))
    torch.testing.assert_close(a, torch.tensor([1., .9, .75, .5, 0.]))
    for grid in (v, a):
        x = torch.tensor([3.])
        solver = UniPC2()
        for s, t in zip(grid, grid[1:]):
            x = solver.advance(x, torch.tensor([2.]), s, t)
        torch.testing.assert_close(x, torch.ones_like(x))
    delayed, _ = shifted_pair(4, 7, 3, [{"first_step": 2}])
    torch.testing.assert_close(delayed[1], torch.tensor(105/106))
