# The prompt around the user's text and the layer that MAGI-2 reads: from MAGI-2, inference/model/text_encoder.py,
# Copyright (c) 2026 SandAI, under the MAGI Model Community License Agreement (see LICENSE).
# Changed: text only, with the layers of ComfyUI's own Qwen3.5, one after the other from the file.
"""The text for MAGI-2: what layer 61 (counted from 0, of 64) of Qwen3.5-27B gives for the user's words, without the final norm.

ComfyUI's node Load CLIP can load the same file, but keeps up to 18 GB of it in RAM, where the experts wait. Here one layer is on the card at a time."""
import torch

RULES = ("以下是本次请求的参考素材。ref_N 是全局槽位编号；figure_N、video_N、\n"
         "audio_N 是各模态内的槽位编号。同一行两个编号指同一个参考槽位。\n"
         "请结合参考素材理解后面的 User Prompt。\n\n")
LABEL, MODEL, LAYERS, WIDTH, MOST = "User Prompt:", "qwen35_27b", 62, 5120, 16384
ROOT, TABLE = "model.language_model.", "model.language_model.embed_tokens.weight"


class TextError(RuntimeError):
    pass


def token_ids(tokenizer, prompt):
    """All tokens of the request, and where the user's words begin. The words are split on their own, as in MAGI-2."""
    ids = lambda text: tokenizer(text, add_special_tokens=False)["input_ids"]
    words = ids(prompt)
    if not prompt.strip():
        raise TextError("The prompt is empty. Write what happens in the clip.")
    if len(words) > MOST:
        raise TextError(f"The prompt is too long: MAGI-2 takes at most {MOST} tokens, and this one has {len(words)}.")
    before = ids("<|im_start|>user\n" + RULES + LABEL) + ids("\n")
    return before + words + ids("<|im_end|>\n"), len(before)


def _qwen():
    try:
        import comfy.ops
        import comfy.text_encoders.qwen35 as qwen
        qwen.QWEN35_MODELS[MODEL], qwen.Qwen35TransformerBlock, comfy.ops.mixed_precision_ops
        return qwen, comfy.ops
    except (ImportError, AttributeError, KeyError) as e:
        raise TextError(f"This ComfyUI does not know Qwen3.5-27B ({e}). Update ComfyUI: this node was made with version 0.50.") from e


def _check(file, keys):
    if TABLE not in keys or file.at[TABLE][1][1] != WIDTH or not file.complete or f"{ROOT}layers.{LAYERS - 1}.input_layernorm.weight" not in keys:
        raise TextError("This file is incomplete or not Qwen3.5-27B in the form that ComfyUI reads. Download qwen3.5_27b_w4a8_int.safetensors.")


@torch.inference_mode(False)                                      # the reader's threads must write into these tensors
@torch.no_grad()
def encode(path, prompt, device, check=lambda: None, progress=lambda done, total: None):
    """[tokens, 5120] on the CPU. Needs about 1 GB of the card and next to no RAM."""
    from .files import SafeFile
    qwen, ops = _qwen()
    device, dtype, file = torch.device(device), torch.bfloat16, SafeFile(path)
    _check(file, file.at)
    ids, start = token_ids(qwen.Qwen35Tokenizer(embedding_size=WIDTH, embedding_key=MODEL).tokenizer, prompt)
    row = {i: file.row(TABLE, i).float() * (file.row(TABLE + "_scale", i).float() if TABLE + "_scale" in file.at else 1) for i in set(ids)}       # only the rows in use
    x, n = torch.stack([row[i] for i in ids])[None].to(device), len(ids)

    class Shape:
        config = qwen._make_config(MODEL)
    rope = qwen.Qwen35Transformer.compute_freqs_cis(Shape, torch.arange(n, device=device)[None], device)
    mask = torch.full((n, n), torch.finfo(x.dtype).min / 4, device=device).triu_(1)                     # as ComfyUI's Llama2_.forward
    attention = qwen.optimized_attention_for_device(device, mask=True, small_input=True)
    kinds, names = ops.mixed_precision_ops({}, dtype, full_precision_mm=True), {}
    for key in file.at:
        if key.startswith(ROOT + "layers."):
            i, name = key[len(ROOT + "layers."):].split(".", 1)
            names.setdefault(int(i), []).append((name, key))
    for i in range(LAYERS):
        check()
        weights = file.load(device, check, block=32 << 20, keys=[key for _, key in names[i] if not key.endswith("comfy_quant")])          # direct reads: the file does not fill the RAM
        read = lambda key: (file if key.endswith("comfy_quant") else weights).tensor(key)                                             # ComfyUI wants the formats in RAM
        layer = qwen.Qwen35TransformerBlock(Shape.config, i, device=device, dtype=dtype, ops=kinds).eval()
        missing = layer.load_state_dict({name: read(key) for name, key in names[i]}, strict=False, assign=True).missing_keys
        if missing:
            raise TextError(f"The text encoder's file lacks {missing[0]} in layer {i}. Download it again.")
        x = layer(x, attention_mask=mask, freqs_cis=rope, optimized_attention=attention)[0]
        del layer
        progress(i + 1, LAYERS)
    x = x[0, start:].float().cpu()
    if not x.isfinite().all():
        raise TextError("The text encoder gave values that are not numbers. Download its file again.")
    return x.bfloat16()
