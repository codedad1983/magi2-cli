"""The shared budget of the attention heads (backend/gate_budget.py). Runs on the CPU."""
import torch

from backend.gate_budget import MOST, head_need, share_out


def test_every_head_once_and_the_average_is_kept():
    torch.manual_seed(0)
    need = torch.rand(64) ** 6
    for keep in (0.05, 0.2, 0.4, 0.8):
        groups = share_out(need, keep)
        assert sorted(h for g, _ in groups for h in g) == list(range(64))
        assert abs(sum(part for _, part in groups) / len(groups) - keep) < 0.01
        assert all(0 < part <= MOST for _, part in groups)


def test_heads_that_matter_read_more():
    need = torch.tensor([1.0] * 8 + [100.0] * 8)
    (low, small), (high, large) = share_out(need, 0.2)
    assert low == list(range(8)) and high == list(range(8, 16)) and large > 3 * small


def test_no_information_means_the_same_budget():
    for need in (torch.zeros(64), torch.full((64,), float("nan"))):
        assert all(abs(part - 0.3) < 1e-3 for _, part in share_out(need, 0.3))


def test_need_is_gate_times_projected_values():
    torch.manual_seed(0)
    weight = torch.randn(64 * 8, 40)
    weight[8:16] = 0  # the projection drops head 1
    gate = torch.ones(500, 64)
    gate[:, 2] = 0  # head 2 is closed
    gate[400:, 3] = 0  # closed for the sound only, which does not count
    need = head_need(gate, torch.randn(500, 8, 8), lambda x, sizes: x @ weight, [400, 100, 0])
    assert need.shape == (64,) and need[1] == 0 and need[2] == 0 and need[3] > 0


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
    print("OK")
