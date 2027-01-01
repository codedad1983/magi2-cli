"""Other people's full attention, for the node 'Attention': every token meets every other token, as with our own kernels, but another package computes it.

flash (exact): PyTorch's FlashAttention with 16-bit numbers, eight heads at a time. SageAttention 2 and 3 (github.com/thu-ml/SageAttention): 8 and 4 bits. kitchen (8-bit): the INT8 attention
of ComfyUI's comfy_kitchen. A package that isn't there is only named in one line, and the clip gets our own full attention.

MAGI-2 has a learned sink in each of its 64 heads: a number that joins the softmax as if it were the score of one more key, whose value is 0. sparse.attention() hands us that key as a row
of zeros, so it has score 0 and counts e^0 = 1 in the sum over all keys, where it should count e^sink. What each package gives us to put that right:
  - its log of the sum L (flash, SageAttention 2): the result times e^L / (e^L - 1 + e^sink) is exact
  - a number per key that is added to its score (kitchen): the sink itself
  - neither (SageAttention 3): the sink counts as score 0, as in Spark-Attn. The sinks lie between -1.3 and 1.4, among thousands of keys."""
import inspect
import logging

import torch

log = logging.getLogger(__name__)
FLASH, SAGE2, SAGE3, KITCHEN = METHODS = ("flash (exact)", "sageattention 2 (8-bit)", "sageattention 3 (4-bit)", "kitchen (8-bit)")
ROWS = 1024                                                          # queries at once in exact()
WRONG = {FLASH: .02, SAGE2: .15, SAGE3: .5, KITCHEN: .15}            # a larger error in trial() is not rounding: something is computed differently from what we expect
TIMES = {FLASH: 2.6, SAGE2: 1., SAGE3: 1., KITCHEN: 1.}              # of our full attention's time, for the estimate. Flash and SageAttention 2: Alisson's times on an RTX 5090 at 65,536 tokens beside ours, from two different runs. The others: not measured
INSTALL = {SAGE2: 'pip install "sageattention==2.2.0" --no-build-isolation',
           SAGE3: "git clone https://github.com/thu-ml/SageAttention && cd SageAttention/sageattention3_blackwell && python setup.py install",
           KITCHEN: "pip install -U comfy-kitchen"}
_way = {}                                                            # device type: which of flash()'s three ways works there


def _package(method):
    """The function of the package that computes this method. ImportError if it isn't there."""
    if method == SAGE2:
        from sageattention import sageattn
        return sageattn
    if method == SAGE3:
        from sageattn3 import sageattn3_blackwell
        return sageattn3_blackwell
    import comfy_kitchen
    if "attn_mask" not in inspect.signature(getattr(comfy_kitchen, "int8_attention", lambda: None)).parameters:
        raise ImportError("this version has no INT8 attention that takes the model's sinks")
    return comfy_kitchen.int8_attention


def ready(method, device):
    """Why this method cannot run here, in one line, or None."""
    if method == FLASH:
        return None
    device, name = torch.device(device), {SAGE2: "sageattention", SAGE3: "sageattn3", KITCHEN: "comfy-kitchen"}[method]
    try:
        _package(method)
    except Exception as e:                                           # a package for another PyTorch or CUDA fails in many ways
        absent = isinstance(e, ModuleNotFoundError) and e.name in ("sageattention", "sageattn3", "comfy_kitchen")
        return f"The package {name} {'is not installed' if absent else f'does not work here ({type(e).__name__}: {e})'}. In ComfyUI's Python: {INSTALL[method]}"
    if method == SAGE3 and device.type == "cuda" and torch.cuda.get_device_capability(device)[0] != 12:
        return "SageAttention 3 needs an RTX 50 card."
    if method == KITCHEN:
        import comfy_kitchen
        if not getattr(comfy_kitchen, "int8_attention_is_available", lambda device: True)(device):
            return "comfy-kitchen has no INT8 attention for this card."
    return None


def exact(q, key, v, sinks, at):
    """The definition, in 32 bits and a few queries at a time. Slow, for every device. Arguments and result as in attend()."""
    out, scale = torch.empty_like(q), q.shape[-1] ** -.5
    keys, values = key.float().T, v.float()
    for i in range(0, q.shape[1], ROWS):
        scores = (q[:, i:i + ROWS].float() @ keys).mul_(scale)
        scores[:, :, at] = sinks[:, None].float()
        out[:, i:i + ROWS] = (scores.softmax(2) @ values).to(out.dtype)
    return out


def _with_sink(y, total, sinks):
    """y was computed with score 0 for the sink; total: the log of the sum over all keys, [G, T]. Never below 0, because the sink alone is 1."""
    return y.mul_((1 + torch.expm1(sinks.float())[:, None] * torch.exp(-total.float().clamp_min(0))).reciprocal_()[..., None])


def flash(q, key, v, sinks, at):
    """PyTorch's FlashAttention, its memory-efficient attention where that is missing (Windows), and plain products where both are."""
    G, T, D = q.shape
    args = q[None], *(x.expand(1, G, T, D) for x in (key, v))
    ways = {"FlashAttention": lambda: torch.ops.aten._scaled_dot_product_flash_attention(*args, 0., False, False),
            "memory-efficient attention": lambda: torch.ops.aten._scaled_dot_product_efficient_attention(*args, None, True)}
    names = [*ways, "plain products"]
    for name in names[names.index(_way.get(q.device.type, names[0])):]:
        if name in ways:
            try:
                y, total, *_ = ways[name]()
            except torch.cuda.OutOfMemoryError:
                raise
            except (RuntimeError, NotImplementedError):              # not in this PyTorch, or not for this card
                continue
            y = _with_sink(y[0], total[0, :, :T], sinks)             # the efficient one rounds the number of rows up
        else:
            y = exact(q, key, v, sinks, at)
        if _way.setdefault(q.device.type, name) != name or name != names[0] and _way.get("told") != name:
            log.info("%s: PyTorch's %s computes it here. The result is the same, slower.", FLASH, name)
            _way["told"] = name
        _way[q.device.type] = name
        return y


def attend(q, key, v, sinks, at, method):
    """The query heads of one key head, as sparse.attend(). q [G, T, 128], key and v [T, 128], BF16 with their positions. Row `at` of all three is 0: the sink's place. sinks [G]. -> [G, T, 128]."""
    if method == FLASH:
        return flash(q, key, v, sinks, at)
    run, one = _package(method), lambda x: x[None, None].contiguous()
    if method == SAGE2:
        y, total = run(q[None].contiguous(), one(key), one(v), tensor_layout="HND", return_lse=True)
        return _with_sink(y[0], total[0], sinks)
    if method == SAGE3:                                              # copies: it wants the keys once per query head, and changes them in place
        G, T, D = q.shape
        return run(q[None].clone(), *(x.expand(1, G, T, D).contiguous().clone() for x in (key, v)))[0]
    more = torch.zeros((1, len(q), 1, len(key)), device=q.device)
    more[0, :, 0, at] = sinks.float()
    return run(q[None], one(key), one(v), attn_mask=more)[0]


def trial(method, device):
    """The error against exact() on small made-up tokens whose sinks count for much, so that a package that treats them differently shows. Returns (error, why it must not be used or None)."""
    G, T, at, gen = 8, 1500, 130, torch.Generator("cpu").manual_seed(0)
    r = lambda *shape: torch.randn(shape, generator=gen)
    centre = .4 * r(6, 128)                                          # tokens of six kinds, and all scores around -5
    q, key = .66 + centre[torch.arange(G * T) % 6].view(G, T, 128) + .3 * r(G, T, 128), -.66 + centre[torch.arange(T) * 7 % 6] + .3 * r(T, 128)
    v, sinks = 1 + centre[torch.arange(T) * 7 % 6] + .3 * r(T, 128), torch.linspace(-3, 3, G)
    q[:, at], key[at], v[at] = 0, 0, 0
    q, key, v = (x.to(device, torch.bfloat16) for x in (q, key, v))
    sinks = sinks.to(device)
    want = exact(q, key, v, sinks if method != SAGE3 else sinks * 0, at).float()
    rows = torch.arange(T, device=q.device) != at                    # nobody reads the sink's own row
    got = attend(q, key, v, sinks, at, method).float()
    error = float((got - want)[:, rows].norm() / want[:, rows].norm())
    return error, None if error <= WRONG[method] else "it gave values that are not numbers" if error != error else f"its result is {100 * error:.0f}% off on this card"


def rule(first, last, layers):
    """The report's words behind the method's name."""
    return f"from step {first} to {last}, nothing left out" + (f", our own full attention in layers {', '.join(map(str, layers))}" if layers else "")
