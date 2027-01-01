import torch

from backend import kept_ram


class Pinned(torch.Tensor):
    def is_pinned(self, device=None):
        return True


def pack(pinned=True):
    t = torch.zeros(100, dtype=torch.uint8)
    return {"gu_q": t.as_subclass(Pinned) if pinned else t, "gu_cb": None}


def test_only_locked_packs_of_this_model(monkeypatch):
    kept_ram.drop()
    kept_ram.put("a", {2: pack()})
    assert kept_ram.held() == 0  # off
    monkeypatch.setattr(kept_ram, "KEEP", True)
    kept_ram.put("a", {2: pack(), 3: pack(pinned=False)})
    kept_ram.put("b", {2: pack()})
    assert kept_ram.held() == 200
    assert kept_ram.take("a", 3) is None
    kept_ram.drop(all_but="a")
    assert kept_ram.take("b", 2) is None
    assert kept_ram.take("a", 2) is not None and kept_ram.take("a", 2) is None
    assert kept_ram.held() == 0


def test_kept_experts_count_as_free_ram(monkeypatch):
    from backend import advisor

    monkeypatch.setattr(advisor, "_detect_ram", lambda: (100.0, 30.0))
    monkeypatch.setattr(kept_ram, "held", lambda: 0)
    assert advisor.automatic_ram_gb() == 8
    monkeypatch.setattr(kept_ram, "held", lambda: 40 * 1024**3)
    assert advisor.automatic_ram_gb() == 48


def test_small_tensors_outlive_the_file(tmp_path, monkeypatch):
    from safetensors.torch import save_file

    from backend.pread_safetensors import PreadSafetensors

    scales = torch.randn(64, 4096)
    save_file({"scales": scales}, tmp_path / "m.safetensors")
    reader = PreadSafetensors(tmp_path / "m.safetensors")
    monkeypatch.setattr(kept_ram, "KEEP", True)
    kept_ram.put("m", {2: {**pack(), "gu_sc": reader.read_tensor("scales", "cpu")}})
    reader.close()
    assert torch.equal(kept_ram.take("m", 2)["gu_sc"], scales)
