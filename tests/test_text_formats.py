"""Every form of the text encoder gives the numbers that its library defines. A small made-up Qwen3.5 is packed in each form, by the libraries' own rules written out here,
and encodes the same prompt as the plain file, to the last bit. python tests/test_text_formats.py COMFYUI, without a card. With the package gguf, its reader is compared too."""
import json, os, shutil, struct, sys, tempfile
ROOT, COMFY = os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.abspath(sys.argv[1])
sys.path[:0] = [COMFY, ROOT]; os.chdir(COMFY); sys.argv = ["main.py"]
from comfy.cli_args import args
args.cpu = True
import numpy as np, torch
from safetensors.torch import save_file
import comfy.ops, comfy.sd
import comfy.text_encoders.qwen35 as qwen
from engine import kept_texts as K, references as R, text as T, text_formats as F

torch.manual_seed(1); rng = np.random.default_rng(1)
HIDDEN, WORDS, KEYS, VALUES, SIDE = 256, 248320, 16, 48, 8
qwen.QWEN35_MODELS[T.MODEL] = dict(hidden_size=HIDDEN, intermediate_size=512, num_hidden_layers=5, num_attention_heads=2, num_key_value_heads=1, linear_num_value_heads=VALUES, linear_key_head_dim=SIDE,
                                   linear_value_head_dim=SIDE, lm_head=True, vision=dict(hidden_size=64, num_heads=2, intermediate_size=128, depth=1))
spell = qwen.Qwen35Tokenizer(embedding_size=HIDDEN, embedding_key=T.MODEL); qwen.Qwen35Tokenizer = lambda **more: spell              # read once: it takes longer than the rest
T.WIDTH = F.WIDTH = HIDDEN; T.LAYERS, F.LAST = 4, 3
home = tempfile.mkdtemp()
b16 = lambda x: x.to(torch.bfloat16).contiguous()


def model():
    """name -> weight of the small model, as Qwen names them."""
    config, out = qwen._make_config(T.MODEL), {}
    with torch.device("meta"):
        blocks = [qwen.Qwen35TransformerBlock(config, i, ops=comfy.ops.disable_weight_init) for i in range(5)]
        eyes = qwen.Qwen35VisionModel({**qwen.QWEN35_VISION_DEFAULTS, **qwen.QWEN35_MODELS[T.MODEL]["vision"], "out_hidden_size": HIDDEN}, ops=comfy.ops.disable_weight_init)
    out[F.TABLE] = b16(torch.randn(WORDS, HIDDEN) * .02)
    for i, block in enumerate(blocks):
        out.update({f"{F.ROOT}layers.{i}.{k}": b16(torch.randn(v.shape) * (.04 if v.ndim > 1 else .1)) for k, v in block.state_dict().items()})
    out.update({F.EYES + k: b16(torch.randn(v.shape) * .05) for k, v in eyes.state_dict().items()})
    return {k: v.float().abs() + .5 if k.endswith(F.FULL) else v for k, v in out.items()}


plain = model()
large = [k for k in plain if k.startswith(F.ROOT + "layers") and plain[k].ndim == 2 and "in_proj_a" not in k and "in_proj_b" not in k]
word = lambda x: torch.from_numpy(np.ascontiguousarray(x).astype(np.uint32).view(np.int32).copy())


def folder(name, tensors, config=None, parts=3):
    """Parts, index and config, as on Hugging Face."""
    path, names, where = os.path.join(home, name), sorted(tensors), {}
    os.makedirs(path)
    for i in range(parts):
        file = f"model-{i + 1:05}-of-{parts:05}.safetensors"
        save_file({k: tensors[k].contiguous() for k in names[i::parts]}, os.path.join(path, file))
        where.update(dict.fromkeys(names[i::parts], file))
    json.dump(dict(weight_map=where), open(os.path.join(path, "model.safetensors.index.json"), "w"))
    json.dump(dict(model_type="qwen3_5", **({"quantization_config": config} if config else {})), open(os.path.join(path, "config.json"), "w"))
    return path


def packed(pack):
    """The model with its large matrices packed -> (tensors of the file, the plain model with the same weights). pack: (rows, columns) -> (parts, weight)"""
    file, same = dict(plain), dict(plain)
    for k in large:
        parts, weight = pack(*plain[k].shape)
        del file[k]
        file.update({k.removesuffix("weight") + n: t for n, t in parts.items()})
        same[k] = b16(weight)
    return file, same


def fp8(n, k):                                                       # Qwen's files, vLLM and SGLang: weight * weight_scale_inv for every block of 128 x 128
    q, s = (torch.randn(n, k) * 20).to(torch.float8_e4m3fn), b16(torch.rand(n // 128, k // 128) * 1e-3)
    return {"weight": q, "weight_scale_inv": s}, q.float() * s.float().repeat_interleave(128, 0).repeat_interleave(128, 1)


def numbers(n, k, group, top=16):
    g = k // group
    return rng.integers(0, top, (n, k)), rng.integers(0, top - 1, (n, g)), (rng.random((n, g)) * .004).astype(np.float16)


def awq(n, k):                                                       # AutoAWQ, WQLinear_GEMM.from_linear and pack_intweight
    q, z, s = numbers(n, k, 128)
    order = [0, 2, 4, 6, 1, 3, 5, 7]
    pack = lambda x: word(sum(x[:, order[i]::8].astype(np.uint32) << 4 * i for i in range(8)))
    return {"qweight": pack(q.T), "qzeros": pack(z.T), "scales": torch.from_numpy(s.T.copy())}, torch.from_numpy((q - z.repeat(128, 1)) * s.astype(np.float32).repeat(128, 1))


def gptq(before, bits=4, mixed=False, middle=False):                 # AutoGPTQ, WQLinear.pack: eight inputs per word, zeros along the outputs, minus 1 in the older layout
    def pack(n, k):
        q, z, s = numbers(n, k, 128, 1 << bits)
        z, group = np.full_like(z, 1 << bits - 1) if middle else z + 1, np.arange(k) // 128
        if mixed:                                                    # desc_act: the groups are not neighbours
            group = rng.permutation(group)
        each = 32 // bits
        qweight = word(sum(q.T[i::each].astype(np.uint32) << bits * i for i in range(each)))
        stored = (z - before).T
        qzeros = word(sum(stored[:, i::each].astype(np.uint32) << bits * i for i in range(each)))
        return {"qweight": qweight, "qzeros": qzeros, "scales": torch.from_numpy(s.T.copy()), "g_idx": torch.from_numpy(group.astype(np.int32))}, torch.from_numpy((q - z[:, group]) * s.astype(np.float32)[:, group])
    return pack


def compressed(zeros):                                               # compressed-tensors, pack_to_int32: the number + 8, eight neighbours per word, zeros packed along the rows
    def pack(n, k):
        q, z, s = numbers(n, k, 32)
        out = {"weight_packed": word(sum(q[:, i::8].astype(np.uint32) << 4 * i for i in range(8))), "weight_scale": b16(torch.from_numpy(s.astype(np.float32))), "weight_shape": torch.tensor([n, k])}
        if zeros:
            out["weight_zero_point"] = word(sum(z[i::8].astype(np.uint32) << 4 * i for i in range(8)))
        return out, torch.from_numpy((q - (z if zeros else np.full_like(z, 8)).repeat(32, 1)).astype(np.float32)) * out["weight_scale"].float().repeat_interleave(32, 1)
    return pack


def int8(n, k):                                                      # compressed-tensors, naive-quantized, a scale per row
    q, s = torch.randint(-127, 128, (n, k), dtype=torch.int8), torch.rand(n, 1) * 3e-4
    return {"weight": q, "weight_scale": s}, q.float() * s


def mlx(n, k):                                                       # mx.dequantize: scale * q + bias
    q, _, s = numbers(n, k, 64)
    s, b = b16(torch.from_numpy(s.astype(np.float32))), b16(torch.randn(n, k // 64) * .01)
    return {"weight": torch.from_numpy(sum(q[:, i::8].astype(np.uint32) << 4 * i for i in range(8))), "scales": s, "biases": b}, torch.from_numpy(q.astype(np.float32)) * s.float().repeat_interleave(64, 1) + b.float().repeat_interleave(64, 1)


def gguf_file(name, model, merged=False, eyes=False):
    """llama.cpp: names, reversed shapes, value heads by turns, norms + 1, -exp(A), matrices in Q8_0."""
    turns = lambda x, dim=0: x.unflatten(dim, (KEYS, VALUES // KEYS, -1)).transpose(dim, dim + 1).flatten(dim, dim + 2)
    back = lambda x: torch.stack([x[:, (v * KEYS + k) * SIDE + i] for k in range(KEYS) for v in range(VALUES // KEYS) for i in range(SIDE)], 1)
    qk, names, tensors, same = 2 * KEYS * SIDE, {v: k for k, v in F.NAMES.items()}, {}, dict(model)

    def q8(x):
        x = x.float().reshape(-1, 32)
        d = (x.abs().amax(1, keepdim=True) / 127).to(torch.float16)
        q = (x / d.float().clamp_min(1e-9)).round().clamp(-127, 127).to(torch.int8)
        return torch.cat((d.view(torch.uint8), q.view(torch.uint8)), 1), d.float() * q.float()
    for key, x in model.items():
        if eyes != key.startswith(F.EYES):
            continue
        if eyes:
            if key.endswith("patch_embed.proj.weight"):
                tensors["v.patch_embd.weight"], tensors["v.patch_embd.weight.1"] = ((1, list(y.shape), y.to(torch.float16)) for y in x.float().unbind(2))
                same[key] = b16(x.to(torch.float16))
            else:
                theirs = next(n for n in [k + e for k in (*F.EYE_NAMES, *(f"v.blk.0.{n}" for n in F.EYE_NAMES)) for e in ("", ".weight", ".bias")] if F._eye(n) == key)
                tensors[theirs] = 0, list(x.shape), x.float()
            continue
        if key == F.TABLE:
            theirs, raw = "token_embd.weight", x
        else:
            _, i, rest = key.removeprefix(F.ROOT).split(".", 2)
            theirs, raw = names[rest], x.float()
            raw = turns(-raw.exp()) if theirs == "ssm_a" else raw + 1 if theirs.endswith("norm.weight") and theirs != "ssm_norm.weight" else raw
            raw = turns(raw) if theirs in ("ssm_dt.bias", "ssm_alpha.weight", "ssm_beta.weight", "attn_gate.weight") else turns(raw, 1) if theirs == "ssm_out.weight" else raw
            raw = torch.cat((raw[:qk], turns(raw[qk:]))) if theirs in ("attn_qkv.weight", "ssm_conv1d.weight") else raw
            raw, theirs = raw.squeeze(1) if theirs == "ssm_conv1d.weight" else raw, f"blk.{i}.{theirs}"
        if x.ndim == 2:
            data, rough = q8(raw)
            tensors[theirs], same[key] = (8, list(raw.shape), data), b16(back(rough.view(raw.shape)) if theirs.endswith("ssm_out.weight") else q8(x)[1].view(x.shape))
        else:
            tensors[theirs] = 0, list(raw.shape), raw.float()
    if merged:
        for i in range(5):
            for new, parts in (("attn_qkv_gate", ("attn_qkv", "attn_gate")), ("ssm_beta_alpha", ("ssm_beta", "ssm_alpha"))):
                a, b = (tensors.pop(f"blk.{i}.{p}.weight", None) for p in parts)
                if a:
                    tensors[f"blk.{i}.{new}.weight"] = 8, [a[1][0] + b[1][0], a[1][1]], torch.cat((a[2], b[2]))
    text = lambda s: struct.pack("<Q", len(s.encode())) + s.encode()
    arch = "clip" if eyes else "qwen35"
    values = [("general.architecture", 8, text(arch))] + [(f"{arch}.{k}", 4, struct.pack("<I", v)) for k, v in (("embedding_length", HIDDEN), ("block_count", 5), ("ssm.group_count", KEYS), ("ssm.time_step_rank", VALUES), ("ssm.state_size", SIDE))]
    values += [("tokenizer.ggml.tokens", 9, struct.pack("<IQ", 8, 3) + text("a") + text("日本") + text("")), ("tokenizer.ggml.token_type", 9, struct.pack("<IQ", 5, 3) + bytes(12))]
    head, body, at = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(values)) + b"".join(text(k) + struct.pack("<I", t) + v for k, t, v in values), [], 0
    for k, (kind, shape, data) in tensors.items():
        data = data.contiguous().view(-1).view(torch.uint8).numpy().tobytes()
        head += text(k) + struct.pack(f"<I{len(shape)}QIQ", len(shape), *shape[::-1], kind, at)
        body.append(data + bytes(-len(data) % 32)); at += len(body[-1])
    path = os.path.join(home, name)
    with open(path, "wb") as f:
        f.write(head + bytes(-len(head) % 32) + b"".join(body))
    return path, same


one = lambda name, tensors: (save_file({k: v.contiguous() for k, v in tensors.items()}, os.path.join(home, name)), os.path.join(home, name))[1]
picture = [R.Group("image", image=rng.integers(0, 255, (256, 320, 3), np.uint8))]
words = ["A fox jumps over a stream.", "Rain."]
encode = lambda path, groups=(): T.encode(path, words, "cpu", groups=groups)
same = lambda a, b: all(torch.equal(x, y) for x, y in zip(a, b)) and len(a) == len(b)

usual = one("usual.safetensors", plain); assert F.plain(usual) and not F.special(usual)
want, seen = encode(usual), encode(usual, picture)
assert want[0].shape[1] == HIDDEN and want[0].dtype == torch.bfloat16 and not torch.equal(want[0][-1], want[1][-1])


def right(path, name, model=None, groups=()):
    assert F.known(path) == name, (path, F.known(path))
    file, good = F.Encoder(path), want
    file.check_full()
    if model is not None:
        use = {}
        for k, x in model.items():
            y = use[k] = file.tensor(k) if k in file.at and k != F.TABLE else x
            assert y.dtype == x.dtype and y.shape == x.shape and torch.allclose(y.float(), x.float(), rtol=.005, atol=1e-6), (name, k)
            assert k not in large or torch.equal(x, y), (name, k)
        assert all(torch.allclose(file.row(F.TABLE, i).float(), model[F.TABLE][i].float(), rtol=.005, atol=1e-6) for i in (0, 77, WORDS - 1)), name          # only rows are read of it
        good = encode(one("same.safetensors", use), groups)
    got = encode(path, groups)
    assert same(got, good) or "GGUF" in name and all((x.float() - y.float()).norm() < .02 * y.float().norm() for x, y in zip(got, good)), name
    print(name, "ok", os.path.basename(path), flush=True)


whole = folder("bf16", plain); right(whole, "BF16"); right(os.path.join(whole, "model.safetensors.index.json"), "BF16"); right(os.path.join(whole, "model-00002-of-00003.safetensors"), "BF16")
assert same(encode(whole, picture), seen)
right(one("renamed.safetensors", {k.replace("model.language_model.", "model.").replace("model.visual.", "visual."): v for k, v in plain.items()}), "BF16")
file, other = packed(fp8); right(folder("fp8", file, dict(quant_method="fp8")), "FP8", other, picture)
file, other = packed(awq); right(folder("awq", file, dict(quant_method="awq", bits=4, group_size=128, version="gemm")), "AWQ", other)
for name, config, pack in (("v1", {}, gptq(1)), ("v2", dict(checkpoint_format="gptq_v2"), gptq(0)), ("order", dict(desc_act=True), gptq(1, mixed=True)), ("8", dict(bits=8), gptq(1, bits=8)), ("2", dict(bits=2), gptq(1, bits=2)),
                           ("symmetric", dict(sym=True), gptq(1, middle=True)), ("qwen", dict(sym=True), gptq(0, middle=True))):
    file, other = packed(pack); right(folder("gptq_" + name, file, dict(quant_method="gptq", **{"bits": 4, **config})), "GPTQ", other)
group = lambda bits: dict(quant_method="compressed-tensors", config_groups=dict(group_0=dict(targets=["Linear"], weights=dict(num_bits=bits))))
for name, pack, bits in (("sym", compressed(False), 4), ("zeros", compressed(True), 4), ("int8", int8, 8)):
    file, other = packed(pack); right(folder("ct_" + name, file, group(bits)), "packed", other)
file, other = packed(mlx)
theirs = {k.replace("model.language_model.", "language_model.model.").replace("model.visual.", "vision_tower."): v.transpose(1, 2) if "conv1d" in k else v.permute(0, 2, 3, 4, 1) if "patch_embed.proj.weight" in k
          else v.float() + 1 if k.startswith(F.ROOT) and k.endswith("norm.weight") and not k.endswith(F.FULL) else v for k, v in file.items()}
right(folder("mlx", theirs, dict(bits=4, group_size=64)), "MLX", other)

os.makedirs(os.path.join(home, "gguf"))
path, other = gguf_file("gguf/Qwen3.5-27B-Q8_0.gguf", plain); right(path, "GGUF Q8_0", other)
find = F.with_eyes; assert find(path).path.startswith(home + os.sep) and find(path).path != path      # a folder with the part that looks at pictures lies one level up: any of them will do
F.with_eyes = lambda path: None
try: encode(path, picture); raise SystemExit("saw without eyes")
except T.TextError as e: assert "mmproj" in str(e)
F.with_eyes = find
eyes, looks = gguf_file("gguf/mmproj-F16.gguf", plain, eyes=True)
key = F.EYES + "patch_embed.proj.weight"; assert F.known(eyes) == "" and F.with_eyes(path).path == eyes and torch.equal(F.Encoder(eyes).tensor(key), looks[key])
right(path, "GGUF Q8_0", {**other, key: looks[key]}, picture)
path, other = gguf_file("gguf/Qwen3.5-27B.gguf", plain, merged=True); right(path, "GGUF", other)

# what lies in the folders, and what is refused
there = F.found([home]); assert there.keys() >= {"bf16/", "fp8/", "awq/", "gguf/Qwen3.5-27B-Q8_0.gguf"} and not any("mmproj" in n or n.endswith(".safetensors") for n in there), there
assert F.known(home) == F.known(os.path.join(home, "nothing")) == F.known(__file__) == ""
nf4 = folder("nf4", {**plain, "model.language_model.layers.0.mlp.up_proj.weight.quant_state.bitsandbytes__nf4": torch.zeros(3)})
try: encode(nf4); raise SystemExit("read nf4")
except F.FormatError as e: assert "bitsandbytes" in str(e) and "GGUF" in str(e)
os.remove(os.path.join(nf4, "model-00003-of-00003.safetensors")); assert F.known(nf4) == ""
try: encode(nf4); raise SystemExit("read a part")
except F.FormatError as e: assert "missing part" in str(e)

# kept texts: a file each, and the usual one as ever
where = os.path.join(home, "texts"); names = [K.paths(p, words, (), "cpu", where)[0] for p in (usual, whole, os.path.join(home, "awq"), path)]; assert len(set(names)) == 4 and K._stamp(usual) == K.stamp(usual)

# ComfyUI's own Load CLIP
target = type("Target", (), dict(params={}, clip=qwen.te(dtype_llama=torch.bfloat16, model_type=T.MODEL), tokenizer=qwen.tokenizer(T.MODEL)))()
clip = comfy.sd.CLIP(target, parameters=1000)
net = getattr(clip.cond_stage_model, T.MODEL).transformer
left = net.load_state_dict({k.replace("model.language_model.", "model.").replace("model.visual.", "visual."): v for k, v in plain.items()}, strict=False); assert set(left.missing_keys) <= {"model.norm.weight", "model.lm_head.weight"} and not left.unexpected_keys, left
with torch.no_grad():
    for p in (net.model.norm.weight, net.model.lm_head.weight): p.zero_()
for groups, good in ((), want), (picture, seen):
    got = T.encode_clip(clip, words, groups=groups)
    assert [x.shape for x in got] == [x.shape for x in good]
    off = max(((x.float() - y.float()).norm() / y.float().norm()).item() for x, y in zip(got, good)); print("Load CLIP, relative difference", off); assert off < .02
try: T.encode_clip(object(), words); raise SystemExit("took another CLIP")
except T.TextError as e: assert "Load CLIP" in str(e)

# the blocks of GGUF against its own library
try:
    import gguf
except ImportError:
    print("the package gguf is not there: its blocks were not compared")
else:
    for kind, (name, weights, size) in F.GGML.items():
        if weights == 1 or name.startswith(("TQ", "IQ1")):
            continue
        raw = rng.integers(0, 256, (64, size), np.uint8)
        for i in (1, 3, -1, -3):
            raw[:, i] &= 0x3b                                        # finite 16-bit scales
        good = torch.from_numpy(gguf.dequantize(raw, gguf.GGMLQuantizationType(kind)).copy()).view(64, -1)
        assert torch.allclose(F.blocks(name, torch.from_numpy(raw)).reshape(64, -1), good, rtol=1e-5, atol=1e-6), name
    print("blocks of GGUF as in its library")
shutil.rmtree(home)
print("all forms of the text encoder give the same text")
