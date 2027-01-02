"""The CPU must not touch the pinned state of joined clips while the card writes it (issue #13). No card needed."""
from types import SimpleNamespace

import torch


def test_waits_before_the_cpu_fills_or_splits_the_state(monkeypatch):
    from backend import clips

    state, late = torch.zeros(6, 8), []   # writes that the card has queued and not finished yet

    def finish():
        while late:
            late.pop(0)()

    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: SimpleNamespace(synchronize=finish))
    monkeypatch.setattr(clips, "joined_context", lambda ctxs, device: SimpleNamespace(rows=[(0, 0, 3), (1, 0, 3)]))
    rope = SimpleNamespace(to=lambda device: torch.zeros(3, 1))
    fail = [True]

    def layer(x, rope, ctx):
        if fail.pop() if fail else False:
            late.append(lambda: x.fill_(-9.0))
            raise torch.cuda.OutOfMemoryError("simulated")
        late.append(lambda: x.add_(1))
        return x

    runner = SimpleNamespace(device=torch.device("cuda"), buffer=lambda *a: state,
                             model=SimpleNamespace(block=SimpleNamespace(layers=[layer])))
    hidden = [torch.full((3, 8), float(i)) for i in range(2)]
    try:
        clips.JoinedClips.__call__(runner, hidden, [rope, rope], [None, None])
    except torch.cuda.OutOfMemoryError:
        pass
    out = clips.JoinedClips.__call__(runner, hidden, [rope, rope], [None, None])   # the step starts again
    assert [float(h.min()) for h in out] == [1.0, 2.0] and [float(h.max()) for h in out] == [1.0, 2.0]
