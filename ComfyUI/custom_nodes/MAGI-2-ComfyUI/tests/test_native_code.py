"""The nodes must work without a clone of the official repository."""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def test_no_external_imports():
    for path in [ROOT / "nodes.py", ROOT / "cli_test.py", *(ROOT / "backend").rglob("*.py")]:
        assert not re.search(r"^\s*(from|import) inference\b", path.read_text(encoding="utf-8"), re.M), path


def test_bundled_code_loads():
    from backend import paths, pipeline
    from backend.native import config, ear_vae, sampling, transformer, turbo_vaed, vae2_2  # noqa: F401

    pipeline.ensure_magi2_imports()
    assert config.load_config(str(pipeline.NATIVE_CONFIG))
    assert paths.find_magi2_code_dir() == ROOT / "backend" / "native"
    assert "inference" not in sys.modules
    assert sampling.latent_lengths(5.0, 25.0, 4)[0] == 32


def test_license_files_are_included():
    for name in ("LICENSE", "NOTICE", "backend/native/licenses/Apache-2.0.txt"):
        assert (ROOT / name).stat().st_size > 1000


def test_no_code_folder_field():
    assert "magi2_code_dir\"" not in (ROOT / "nodes.py").read_text(encoding="utf-8")


def test_old_code_folder_is_not_used_as_model(tmp_path):
    from backend.paths import drop_old_code_dir

    old = tmp_path / "MAGI-2" / "inference" / "model"
    old.mkdir(parents=True)
    (old / "magi2.py").write_text("")
    assert drop_old_code_dir(str(tmp_path / "MAGI-2")) == ""
    assert drop_old_code_dir("/models/magi2.safetensors") == "/models/magi2.safetensors"


def test_newer_packages_are_accepted():
    import pytest

    from backend.native.text_encoder import check_transformers

    for version in ("5.17.0", "5.19.0", "5.20.0.dev0", "6.0.0"):
        check_transformers(version)
    with pytest.raises(RuntimeError, match="or newer"):
        check_transformers("4.57.1")
    for name in ("requirements.txt", "pyproject.toml"):
        assert not re.search(r"[a-z\]]==\d", (ROOT / name).read_text(encoding="utf-8")), name


def test_native_code_does_not_compile():
    for path in (ROOT / "backend" / "native").glob("*.py"):
        assert "@torch.compile" not in path.read_text(encoding="utf-8"), path


def test_one_latent_makes_one_image():
    from backend.native.sampling import latent_lengths, tail_frames

    assert latent_lengths(0.04, 12.5, 4)[0] == 1 and tail_frames(12.5) == 0


def test_processor_chat_template_fallback(tmp_path):
    from types import SimpleNamespace
    import pytest

    from backend.native.text_encoder import ensure_processor_chat_template

    # 1. Copies tokenizer.chat_template when processor.chat_template is None
    proc = SimpleNamespace(chat_template=None, tokenizer=SimpleNamespace(chat_template="{{ messages }}"))
    ensure_processor_chat_template(proc, tmp_path)
    assert proc.chat_template == "{{ messages }}"

    # 2. Falls back to chat_template.jinja on disk when both are None
    (tmp_path / "chat_template.jinja").write_text("{{ jinja }}", encoding="utf-8")
    proc2 = SimpleNamespace(chat_template=None, tokenizer=SimpleNamespace(chat_template=None))
    ensure_processor_chat_template(proc2, tmp_path)
    assert proc2.chat_template == "{{ jinja }}"

    # 3. Raises clear error when no template exists anywhere
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    proc3 = SimpleNamespace(chat_template=None, tokenizer=SimpleNamespace(chat_template=None))
    with pytest.raises(ValueError, match="Qwen/Qwen3.5-27B"):
        ensure_processor_chat_template(proc3, empty_dir)


def test_text_encoder_requests_all_hidden_states():
    """transformers 5.27+ fills unrequested indices with None when output_hidden_states is a list."""
    for rel in ("backend/qwen_w4a8.py", "backend/native/text_encoder.py"):
        src = (ROOT / rel).read_text(encoding="utf-8")
        assert "output_hidden_states=True" in src, rel
        assert not re.search(r"output_hidden_states\s*=\s*\[", src), rel


def test_linux_exact_pin_avoids_madv_hugepage():
    """MADV_HUGEPAGE before cudaHostRegister can stall Linux pinning by ~85x (41.6s -> 0.49s)."""
    src = (ROOT / "backend" / "pread_safetensors.py").read_text(encoding="utf-8")
    assert "libc.madvise(" not in src or "_MMAP_MADV_HUGEPAGE" not in src.split("def _alloc_exact_pinned_u8", 1)[1].split("def ", 1)[0]


def test_triton_safe_sr_upcasts_fp8_on_ampere(monkeypatch):
    """Ampere (sm_80/sm_86) lacks fp8e4nv in Triton, so group scales upcast to fp32 bit-exactly."""
    from types import SimpleNamespace
    import torch
    from backend import progressive_experts as pe
    from backend import w4a8_ops as wo

    class _FakeCudaTensor:
        def __init__(self, t, idx=0):
            self._t = t
            self.dtype = t.dtype
            self.is_cuda = True
            self.device = SimpleNamespace(index=idx)

        def to(self, dtype):
            return _FakeCudaTensor(self._t.to(dtype), self.device.index)

        def contiguous(self):
            return self

    base = torch.ones(4, dtype=torch.float32).to(torch.float8_e4m3fn)
    for mod in (pe, wo):
        mod._SM89_CACHE.clear()
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (8, 6))
        out_3090 = mod._triton_safe_sr(_FakeCudaTensor(base, idx=0))
        assert out_3090.dtype == torch.float32, mod.__name__
        mod._SM89_CACHE.clear()
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (8, 9))
        out_4090 = mod._triton_safe_sr(_FakeCudaTensor(base, idx=0))
        assert out_4090.dtype == torch.float8_e4m3fn, mod.__name__
        mod._SM89_CACHE.clear()
