"""The refiner's block attention against the same thing written plainly, with a mask."""
import torch
from backend import refiner as R


def weights(index, width=R.WIDTH):
    m, lin = (3 if index in R.MIXED else 1), {}
    g = torch.Generator().manual_seed(index)
    def matrix(o, i): return torch.randn(m * o, i, generator=g).bfloat16() / i ** 0.5
    names = {"attention.pre_norm": width, "attention.q_norm": R.DIM, "attention.k_norm": R.DIM, "mlp.pre_norm": width}
    lin.update({n + ".weight": torch.randn(m * d, generator=g) * 0.1 for n, d in names.items()})
    for n, o, i in (("attention.linear_qkv", 6144, 4096), ("attention.linear_g", 32, 4096),
                    ("attention.linear_proj", 4096, 4096), ("mlp.up_gate_proj", 64, 4096), ("mlp.down_proj", 4096, 32)):
        lin[n + ".weight"] = matrix(o, i)
    return lin


def plain(layer, x, video, cos, sin, order, shape):
    out = []
    kind_of = lambda i: R.VIDEO if i < video else R.TEXT
    qs, ks, vs, gs = [], [], [], []
    for a, b in ((0, video), (video, len(x))):
        kind = kind_of(a)
        h = layer.norm("attention.pre_norm", x[a:b], kind).bfloat16()
        q, k, v = (h @ layer.part("attention.linear_qkv", kind).T).split([4096, 1024, 1024], 1)
        qs.append(layer.norm("attention.q_norm", q.view(-1, 32, 128), kind))
        ks.append(layer.norm("attention.k_norm", k.reshape(-1, 8, 128), kind)); vs.append(v.reshape(-1, 8, 128).float())
        gs.append((h @ layer.part("attention.linear_g", kind).T).float().sigmoid())
    q, k, v, gate = (torch.cat(z) for z in (qs, ks, vs, gs))
    q, k = R._turn(q, cos, sin), R._turn(k, cos, sin)
    t, h, w = shape
    at = torch.stack([order // (h * w) // 8, order // w % h // 4, order % w // 4], 1)
    mask = torch.ones(len(x), len(x), dtype=torch.bool)
    mask[:video, :video] = ((at[:, None] - at[None]).abs() <= 2).all(-1)
    k, v = k.repeat_interleave(4, 1), v.repeat_interleave(4, 1)
    y = torch.nn.functional.scaled_dot_product_attention(*(z.float().transpose(0, 1) for z in (q, k, v)), attn_mask=mask)
    y = (y.transpose(0, 1) * gate[..., None]).reshape(len(x), -1).bfloat16()
    return torch.cat([y[a:b] @ layer.part("attention.linear_proj", kind_of(a)).T for a, b in ((0, video), (video, len(x)))])


def test_blocks_match_a_plain_mask():
    for index, shape in ((2, (19, 13, 18)), (0, (9, 14, 10))):   # uneven edges on purpose
        t, h, w = shape
        blocks, video = R.Blocks(*shape), t * h * w
        assert sorted(torch.cat([q.flatten() for q, _ in blocks.groups]).tolist()) == list(range(video))
        assert torch.equal(blocks.order[blocks.back], torch.arange(video))
        x = torch.randn(video + 7, R.WIDTH, generator=torch.Generator().manual_seed(3))
        cos, sin = R.positions(*shape, blocks, 7)
        layer = R.Layer(weights(index), index)
        a = layer.attention(x.clone(), video, cos, sin, blocks, 20000) - x
        b = plain(layer, x, video, cos, sin, blocks.order, shape).float()
        assert (a - b).norm() / b.norm() < 0.02, (index, float((a - b).norm() / b.norm()))


def test_start_noise():
    keep, noise = R.start_noise(220)
    assert abs(keep - 0.839) < 1e-3 and abs(keep ** 2 + noise ** 2 - 1) < 1e-9
    z = R.enlarge(torch.randn(1, 48, 5, 4, 6), 8, 12)
    assert z.shape == (1, 48, 9, 8, 12)


def test_whole_stage(tmp_path):
    from safetensors.torch import save_file
    g = torch.Generator().manual_seed(1)
    names = {}
    small = {i: weights(i) for i in (0, 2)}
    for i in range(R.LAYERS):
        names.update({f"block.layers.{i}.{k}": v.clone() for k, v in small[0 if i in R.MIXED else 2].items() if "linear_qkv" not in k and "linear_proj" not in k})
    r = lambda *s: torch.randn(*s, generator=g) / s[-1] ** 0.5
    names.update({"pre_adapter.video_embedder.weight": r(4096, 48), "pre_adapter.video_embedder.bias": r(4096),
                  "pre_adapter.text_embedder.weight": r(4096, 5120), "pre_adapter.text_embedder.bias": r(4096),
                  "post_adapter.final_norm_video.weight": r(4096), "post_adapter.final_linear_video.weight": r(48, 4096)})
    save_file(names, str(tmp_path / "a.safetensors"))
    low = {}
    for i in range(R.LAYERS):
        m = (3,) if i in R.MIXED else ()
        low[f"block.layers.{i}.attention.linear_g.lora_A.student_low"] = r(*m, 4, 4096)
        low[f"block.layers.{i}.attention.linear_g.lora_B.student_low"] = r(*m, 32, 4)
    torch.save(low, tmp_path / "adapters.pt")
    layers, ends = R.load(str(tmp_path), str(tmp_path / "adapters.pt"), "cpu")
    want = names["block.layers.0.attention.linear_g.weight"].float().view(3, 32, 4096)[1] + low["block.layers.0.attention.linear_g.lora_B.student_low"][1] @ low["block.layers.0.attention.linear_g.lora_A.student_low"][1]
    assert torch.allclose(layers[0]["attention.linear_g.weight"].float().view(3, 32, 4096)[1], want, atol=2e-3)
    for i in range(R.LAYERS):   # shared between layers: the test stays small
        layers[i].update({k: v for k, v in small[0 if i in R.MIXED else 2].items() if "linear_qkv" in k or "linear_proj" in k})
    clip = torch.randn(48, 3, 4, 6)
    out = R.refine({"video_lat": clip, "video_lats": [clip], "audio_lat": "kept", "fps": 12.5}, [torch.randn(5, 5120)],
                   (layers, ends), 192, 128, 7, "cpu")
    assert out["video_lat"].shape == (48, 5, 8, 12) and out["video_lat"].isfinite().all()
    assert out["fps"] == 25.0 and out["audio_lat"] == "kept" and (out["width"], out["height"]) == (192, 128)


def test_trained_size():
    assert R.trained_size(896, 512) == (1920, 1088) and R.trained_size(512, 896) == (1088, 1920)
    assert R.trained_size(672, 384) == (1440, 816) and R.trained_size(640, 352) == (1360, 752)


def test_int8_file_gives_nearly_the_same_weights(tmp_path):
    """The packed file against the shards, with and without the one-step LoRA, and what the node lists."""
    import json
    import pytest
    from safetensors.torch import save_file
    from backend import refiner_quant as Q
    from build_refiner import build
    g, r = torch.Generator().manual_seed(2), lambda *s: torch.randn(*s, generator=g)
    shards, out = tmp_path / "shards", tmp_path / "out"
    shards.mkdir()
    name = "block.layers.0.attention.linear_g.weight"
    tensors = {name: r(96, 4000).bfloat16(), "block.layers.0.mlp.pre_norm.weight": r(64), "post_adapter.final_linear_video.weight": r(8, 16),
               **{f"block.layers.{i}.mlp.pre_norm.weight": r(8) for i in range(1, R.LAYERS)}}
    save_file(tensors, str(shards / "a.safetensors"))
    (shards / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {k: "a.safetensors" for k in tensors}}))
    for kind in (False, True):
        build(shards, out / f"magi2_refiner_{'int8' if kind else 'bf16'}.safetensors", "cpu", kind)
    low = {name.replace(".weight", f".lora_{k}.student_low"): t for k, t in (("A", r(3, 4, 4000) / 60), ("B", r(3, 32, 4) / 10))}
    torch.save(low, tmp_path / "adapters.pt")
    for adapter in ("", str(tmp_path / "adapters.pt")):
        full, small = (R.load(str(out / f"magi2_refiner_{k}.safetensors"), adapter, "cpu") for k in ("bf16", "int8"))
        a, b = full[0][0]["attention.linear_g.weight"], small[0][0]["attention.linear_g.weight"]
        assert isinstance(b, Q.PackedWeight) and b.q.dtype == torch.int8
        assert 0 < (a.float() - b.to("cpu").float()).norm() / a.float().norm() < 0.01
        assert torch.equal(full[0][0]["mlp.pre_norm.weight"], small[0][0]["mlp.pre_norm.weight"])
    with pytest.raises(ValueError, match="Multiple refiner"):
        R.load(str(out), "", "cpu")
    with pytest.raises(ValueError, match="new file"):
        build(shards, out / "magi2_refiner_int8.safetensors", "cpu", True)


def test_every_file_of_the_download_folder_is_listed(tmp_path, monkeypatch):
    from backend import paths
    folder = tmp_path / "magi2_refiner"
    folder.mkdir()
    for name in ("magi2_refiner_bf16.safetensors", "magi2_refiner_int8_convrot.safetensors"):
        (folder / name).touch()
    monkeypatch.setattr(paths, "_folder_roots", lambda kinds: [tmp_path])
    singles = ["magi2_refiner/magi2_refiner_bf16.safetensors", "magi2_refiner/magi2_refiner_int8_convrot.safetensors"]
    assert R.choices(False) == singles
    (folder / "model.safetensors.index.json").touch()
    assert R.choices(False) == singles + ["magi2_refiner"]


def test_the_lists_hold_only_what_fits(tmp_path, monkeypatch):
    from backend import paths
    models, loras = tmp_path / "diffusion_models", tmp_path / "loras"
    for file in (models / "magi2_refiner_int8_convrot.safetensors", loras / "adapters.pt", loras / "other_refiner_lora.safetensors"):
        file.parent.mkdir(exist_ok=True)
        file.touch()
    monkeypatch.setattr(paths, "_folder_roots", lambda kinds: [tmp_path / k for k in kinds if (tmp_path / k).exists()])
    assert R.choices(False) == ["magi2_refiner_int8_convrot.safetensors"]
    assert R.choices(True) == ["adapters.pt"]   # saved from the browser, without its folder
    assert R.where("adapters.pt") == str(loras / "adapters.pt")
    (loras / R.DEFAULT_ADAPTER).touch()
    assert R.DEFAULT_ADAPTER in R.choices(True) and R.DEFAULT_ADAPTER not in R.choices(False)


def test_resolve_size_and_fit_box():
    assert R.resolve_size(896, 512, "Trained size (about 2.1x)") == (1920, 1088)
    assert R.resolve_size(1280, 720, "Exactly 2x") == (2560, 1440)
    assert R.resolve_size(1280, 720, "Same size (2x FPS only)") == (1280, 720)
    assert R.resolve_size(896, 512, "2560 x 1440") == (2560, 1440)
    assert R.resolve_size(512, 896, "2560 x 1440") == (1440, 2560)
    assert R.resolve_size(1280, 544, "2560 x 1440") == (2560, 1088)
    assert R.resolve_size(1280, 720, "3840 x 2160") == (3840, 2160)
    assert R.resolve_size(720, 1280, "3840 x 2160") == (2160, 3840)


def test_blend_shares_partition_of_unity():
    for total, count, overlap, edge in ((160, 2, 16, 4), (240, 4, 16, 4), (192, 3, 16, 0)):
        spans = R.split_side(total, count, block=4, overlap=overlap)
        assert len(spans) >= 2
        shares = R.blend_shares(spans, edge=edge)
        acc = torch.zeros(total)
        for (a, b), w in zip(spans, shares):
            assert w.shape == (b - a,)
            acc[a:b] += w
        assert torch.allclose(acc, torch.ones(total), atol=1e-6), (spans, acc)


def test_plan_cuts_and_execution_ways():
    # 1088p (5s) fits on a 32 GB GPU without tiling
    t_s, h_s, w_s = R.plan_cuts(33, 68, 120, free_vram=28e9, free_ram=60e9)
    assert t_s == [(0, 33)] and h_s == [(0, 68)] and w_s == [(0, 120)]

    # 4K (5s) with tight RAM auto-splits spatially
    t_s, h_s, w_s = R.plan_cuts(33, 135, 240, free_vram=10e9, free_ram=16e9)
    assert len(h_s) * len(w_s) > 1

    # Explicit picture_parts=4 on 1440p splits into at least 4 spatial tiles
    t_s, h_s, w_s = R.plan_cuts(33, 90, 160, free_vram=28e9, free_ram=60e9, picture_parts=4)
    assert len(h_s) * len(w_s) >= 4

    # Explicit picture_parts=1 keeps frame whole
    t_s, h_s, w_s = R.plan_cuts(33, 135, 240, free_vram=10e9, free_ram=16e9, picture_parts=1)
    assert h_s == [(0, 135)] and w_s == [(0, 240)]

    # Low VRAM on >1088p plane exposes row-streamed KV fallback
    ways = R.execution_ways(33 * 90 * 160, 90 * 160, free_vram=8e9, row_width=160)
    assert any(kv == "rows" for _, kv, _, _ in ways)


def test_work_engine_matches_flat_predict_across_memory_modes():
    g = torch.Generator().manual_seed(11)
    r = lambda *s: torch.randn(*s, generator=g) / s[-1] ** 0.5
    ends = {
        "pre_adapter.video_embedder.weight": r(4096, 48),
        "pre_adapter.video_embedder.bias": r(4096),
        "pre_adapter.text_embedder.weight": r(4096, 5120),
        "pre_adapter.text_embedder.bias": r(4096),
        "post_adapter.final_norm_video.weight": r(4096),
        "post_adapter.final_linear_video.weight": r(48, 4096),
    }
    w0, w2 = weights(0), weights(2)
    get_layer = lambda i: w0 if i in R.MIXED else w2
    latent = torch.randn(1, 48, 5, 9, 10, generator=g)   # uneven edges on purpose
    text = torch.randn(6, 5120, generator=g)

    ref = R.predict(latent, text, ends, get_layer, dtype=torch.float32)
    outputs = []
    for way in (
        ("card", "card", 8, 4096),
        ("cpu", "card", 4, 128),
        ("cpu", "cpu", 2, 64),
        ("cpu", "rows", 2, 64),
    ):
        got = R.predict_tile(latent, text, ends, get_layer, device="cpu", way=way)
        rel = float((got - ref).norm() / ref.norm())
        assert rel < 0.01, (way, rel)  # 30 BF16 layers with different key ordering match to <1%
        outputs.append(got)
    # All four memory modes must produce identical outputs to each other.
    for other in outputs[1:]:
        assert torch.allclose(outputs[0], other, atol=1e-5, rtol=1e-5)


def test_refine_tiled_and_flexible_fps(monkeypatch):
    g = torch.Generator().manual_seed(19)
    r = lambda *s: torch.randn(*s, generator=g) / s[-1] ** 0.5
    ends = {
        "pre_adapter.video_embedder.weight": r(4096, 48),
        "pre_adapter.video_embedder.bias": r(4096),
        "pre_adapter.text_embedder.weight": r(4096, 5120),
        "pre_adapter.text_embedder.bias": r(4096),
        "post_adapter.final_norm_video.weight": r(4096),
        "post_adapter.final_linear_video.weight": r(48, 4096),
    }
    w0, w2 = weights(0), weights(2)
    layers = [w0 if i in R.MIXED else w2 for i in range(R.LAYERS)]
    clip = torch.randn(48, 3, 4, 6, generator=g)

    # Verify non-12.5fps input doubles cleanly (25 -> 50 fps) and progress callback fires
    calls = []
    out = R.refine(
        {"video_lat": clip, "video_lats": [clip], "audio_lat": "kept", "fps": 25.0},
        [torch.randn(4, 5120, generator=g)],
        (layers, ends),
        96,
        64,
        123,
        device="cpu",
        progress=lambda d, tot: calls.append((d, tot)),
    )
    assert out["fps"] == 50.0 and out["video_lat"].shape == (48, 5, 4, 6)
    assert calls[-1] == (R.LAYERS, R.LAYERS)

    # Verify spatial tiling path (with smaller overlap for fast CPU test) and OOM auto-split recovery
    monkeypatch.setattr(R, "SIDE_OVERLAP", 4)
    monkeypatch.setattr(R, "SIDE_EDGE", 1)
    seen_places = []
    orig_predict_tile = R.predict_tile

    def spy_predict_tile(tile, words, e, layer_fn, device="cuda", way=None, tick=None, place=None):
        seen_places.append((tile.shape[-2:], place))
        if tile.shape[-1] == 12:
            raise torch.OutOfMemoryError("simulated OOM on whole frame")
        return orig_predict_tile(tile, words, e, layer_fn, device=device, way=way, tick=tick, place=place)

    monkeypatch.setattr(R, "predict_tile", spy_predict_tile)
    clip_big = torch.randn(48, 2, 12, 12, generator=g)
    out2 = R.refine(
        {"video_lat": clip_big, "video_lats": [clip_big], "audio_lat": "kept", "fps": 12.5},
        [torch.randn(3, 5120, generator=g)],
        (layers, ends),
        192,
        192,
        7,
        device="cpu",
        picture_parts=1,
    )
    assert out2["video_lat"].shape == (48, 3, 12, 12) and out2["video_lat"].isfinite().all()
    # Whole-frame attempts exhausted all memory ways, then auto-split into 2 overlapping spatial tiles
    tiled_places = [p for shape, p in seen_places if shape != (12, 12)]
    assert len(tiled_places) == 2 and tiled_places[0] != tiled_places[1]
