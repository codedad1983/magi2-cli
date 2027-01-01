"""Flash, SageAttention 2 and 3 and Kitchen's INT8 with MAGI-2's sinks, against exact attention on the processor. Stand-ins take the packages' places: they compute exactly, take the same
arguments, return the same things and refuse what the packages refuse. python tests/test_other_attention.py"""
import os, sys, types
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import tests.fake_card  # noqa
from engine import estimate as E, other_attention as O, sparse as S, steps
from engine.report import Changed

FLASH, SAGE2, SAGE3, KITCHEN = O.METHODS
torch.manual_seed(0)
G, T, D, at = 8, 700, 128, 130


def sums(q, k, v, more=0.):
    """[1, H, n, D], as many heads each -> the result and the log of the sum"""
    scores = q.float() @ k.float().transpose(2, 3) * q.shape[-1] ** -.5 + more
    return (scores.softmax(3) @ v.float()).to(q.dtype), scores.logsumexp(3)


def grouped(q, k, v):
    assert q.dim() == k.dim() == 4 and q.dtype == k.dtype == v.dtype == torch.bfloat16 and k.shape == v.shape and q.shape[1] % k.shape[1] == 0
    return (x.repeat_interleave(q.shape[1] // k.shape[1], 1) for x in (k, v))


def sageattn(q, k, v, tensor_layout="HND", is_causal=False, sm_scale=None, return_lse=False, *, smooth_k=True):
    assert tensor_layout == "HND" and return_lse and all(x.is_contiguous() for x in (q, k, v))
    return sums(q, *grouped(q, k, v))


def sageattn3_blackwell(q, k, v, attn_mask=None, is_causal=False, per_block_mean=True):
    assert q.shape == k.shape == v.shape and attn_mask is None and all(x.is_contiguous() for x in (q, k, v))
    k -= k.mean(-2, keepdim=True)                                    # in place, as the package does
    return sums(q, k, v)[0]


def int8_attention(q, k, v, *, scale=None, attn_mask=None):
    assert scale is None and attn_mask.shape == (1, q.shape[1], 1, k.shape[2]) and attn_mask.dtype == torch.float32
    return sums(q, *grouped(q, k, v), attn_mask)[0]


def put(**packages):
    for name in ("sageattention", "sageattn3", "comfy_kitchen"):
        sys.modules[name] = packages.get(name)                       # None: "import" fails, as if it were not there


kitchen = types.SimpleNamespace(int8_attention=int8_attention, int8_attention_is_available=lambda device: True, sol_attn_is_available=lambda *a: True, sol_attn=None)
everything = dict(sageattention=types.SimpleNamespace(sageattn=sageattn), sageattn3=types.SimpleNamespace(sageattn3_blackwell=sageattn3_blackwell), comfy_kitchen=kitchen)
put(**everything)
q, key, v, sinks = (torch.randn(G, T, D) - .7).bfloat16(), (torch.randn(T, D) * .6 + .7).bfloat16(), (torch.randn(T, D) + 1).bfloat16(), torch.linspace(-1.3, 1.4, G)
q[:, at], key[at], v[at] = 0, 0, 0
want = torch.empty(G, T, D)                                          # written out here once more: softmax over the real keys and the sink
others = [i for i in range(T) if i != at]
for h in range(G):
    e = (q[h].double() @ key[others].double().T / D ** .5).exp()
    want[h] = (e @ v[others].double() / (e.sum(1, keepdim=True) + sinks[h].double().exp())).float()
off = lambda y, w=want: float((y.float() - w)[:, others].norm() / w[:, others].norm())
nothing = O.exact(q, key, v, sinks * 0, at)
assert off(O.exact(q, key, v, sinks, at)) < .004 < .05 < off(nothing), (off(O.exact(q, key, v, sinks, at)), off(nothing))          # here the sinks count for much
kept = [x.clone() for x in (q, key, v)]
for method in O.METHODS:
    error = off(O.attend(q, key, v, sinks, at, method), nothing.float() if method == SAGE3 else want)
    assert error < .01, (method, error)
    assert all(torch.equal(a, b) for a, b in zip(kept, (q, key, v))), f"{method} changed what the next heads need"
    print(f"{method}: {100 * error:.2f}% from exact attention")
assert O._way["cpu"] == "plain products"                             # the processor has neither of PyTorch's two

# PyTorch's two on a card: both give the log of the sum, the second one with too many rows
O._way.clear()
real, asked = torch.ops, []
def flash_op(q, k, v, dropout, causal, debug):
    asked.append("flash"); assert (dropout, causal, debug) == (0., False, False)
    return *sums(q, k, v), None, None
def efficient_op(q, k, v, mask, log):
    asked.append("efficient"); assert mask is None and log is True
    y, total = sums(q, k, v); return y, torch.cat((total, torch.full((1, G, 4), 99.)), 2), None
def lacks(*a):
    asked.append("none"); raise RuntimeError("Torch was not compiled with flash attention.")
def full(*a):
    raise torch.cuda.OutOfMemoryError("made up")
for ops, names in (((flash_op, efficient_op), ["flash"] * 2), ((lacks, efficient_op), ["none", "efficient", "efficient"]), ((lacks, lacks), ["none", "none"])):
    O._way.clear(); asked.clear()
    torch.ops = types.SimpleNamespace(aten=types.SimpleNamespace(_scaled_dot_product_flash_attention=ops[0], _scaled_dot_product_efficient_attention=ops[1]))
    assert off(O.attend(q, key, v, sinks, at, FLASH)) < .01 and off(O.attend(q, key, v, sinks, at, FLASH)) < .01 and asked == names, asked          # what a PyTorch lacks is asked once
torch.ops.aten._scaled_dot_product_flash_attention = full; O._way.clear()
try: O.attend(q, key, v, sinks, at, FLASH); raise SystemExit("a full card must be said")
except torch.cuda.OutOfMemoryError: pass
torch.ops = real; O._way.clear()

# the trial on the user's card: right ones pass, one that forgets the sink or treats it otherwise does not
for method in O.METHODS:
    error, why = O.trial(method, "cpu"); assert why is None and error < .01, (method, error, why)
def coarse(bits):                                                    # rounding as the packages do it, or coarser: one scale per tile of 128
    def r(x):
        tiles = torch.nn.functional.pad(x.float(), (0, 0, 0, -x.shape[-2] % 128)).unflatten(-2, (-1, 128)); s = tiles.abs().amax((-1, -2), keepdim=True).clamp_min(1e-9) / (2 ** (bits - 1) - 1)
        return ((tiles / s).round() * s).flatten(-3, -2)[..., :x.shape[-2], :].to(x.dtype)
    return r
eight, four = coarse(8), coarse(4)
def smooth(q, k, v, r, more=0.):
    mean = k.float().mean(2, keepdim=True); y, total = sums(r(q), r((k.float() - mean).to(k.dtype)), v, more)
    return y, total + (q.float() @ mean.transpose(2, 3))[..., 0] / D ** .5
rounds = {SAGE2: dict(sageattention=types.SimpleNamespace(sageattn=lambda q, k, v, **a: smooth(q, *grouped(q, k, v), eight))),
          SAGE3: dict(sageattn3=types.SimpleNamespace(sageattn3_blackwell=lambda q, k, v: smooth(q, k, v, four)[0])),
          KITCHEN: dict(comfy_kitchen=types.SimpleNamespace(int8_attention=lambda q, k, v, attn_mask=None: smooth(q, *grouped(q, k, v), eight, attn_mask)[0]))}
wrong = {SAGE2: dict(sageattention=types.SimpleNamespace(sageattn=lambda q, k, v, **a: (sums(q, *grouped(q, k, v))[0], torch.full((1, G, q.shape[2]), 50.)))),
         SAGE3: dict(sageattn3=types.SimpleNamespace(sageattn3_blackwell=lambda q, k, v: q * float("nan"))),
         KITCHEN: dict(comfy_kitchen=types.SimpleNamespace(int8_attention=lambda q, k, v, attn_mask=None: sums(q, *grouped(q, k, v))[0]))}
for method in (SAGE2, SAGE3, KITCHEN):
    put(**rounds[method]); a, why = O.trial(method, "cpu"); assert why is None, (method, a, why)
    put(**wrong[method]); b, bad = O.trial(method, "cpu"); assert bad and ("not numbers" if method == SAGE3 else "off on this card") in bad, (method, b)
    print(f"{method}: the trial gives {100 * a:.1f}% for its rounding and {100 * b:.0f}% for a wrong sink")

# what isn't installed is one line with the command; a damaged package too
put(); S.k.ready = lambda: False                                   # our own kernels are not the question here
for method, name in ((SAGE2, "sageattention"), (SAGE3, "sageattn3"), (KITCHEN, "comfy-kitchen")):
    why = S.ready("cpu", method); assert "\n" not in why and f"{name} is not installed" in why and O.INSTALL[method] in why, why
assert S.ready("cpu", FLASH) is None and "comfy_kitchen" in S.ready("cpu") and "comfy_kitchen" in S.ready("cpu", "spark")
put(comfy_kitchen=types.SimpleNamespace(int8_attention=lambda q, k, v: q)); assert "does not work here" in S.ready("cpu", KITCHEN)
put(comfy_kitchen=types.SimpleNamespace(int8_attention=int8_attention, int8_attention_is_available=lambda d: False)); assert "for this card" in S.ready("cpu", KITCHEN)
put(**everything); assert all(S.ready("cpu", m) is None for m in O.METHODS)

# the node's choice, the report's line and the clip: all steps and layers unless the user says otherwise
S.rehearse, levels = lambda choice, device: None, steps.schedule()[0]
clip = lambda choice, refs=(None, None): S.give(types.SimpleNamespace(name="a", V=2560, sizes=[2560, 100, 28], grid=(10, 1, 256), rope=torch.zeros(2688, 96), refs=refs, sparse=None), choice, levels)
for method in O.METHODS:
    c = clip(S.choose(method), (torch.zeros(8, 48), None)); s = c.sparse
    assert c.attention_note == f"Attention: {method} from step 1 to 16, nothing left out (automatic)." and not isinstance(c.attention_note, Changed), c.attention_note
    assert s.first == 1 and not any(s.whole(i) for i in range(40))
    s.begin(1.); s.report(True)
    c = clip(S.choose(method, first_step=3, last_step=9, full_layers="0-1", tau=1.)); assert c.attention_note.startswith(f"Attention: {method} from step 3 to 9, nothing left out, our own full attention in layers 0, 1 (") and c.attention_note.endswith(f"tau does nothing with {method}."), c.attention_note
    y = S.attend(q, key, v, sinks, at, S.choose(method), 0.); assert off(y, nothing.float() if method == SAGE3 else want) < .01
extra = {m: -E.attention_saved(E._attention({"method": m, "first_step": 1}), 3, 61700) for m in O.METHODS}
assert extra[FLASH] > 10 and all(extra[m] == 0 for m in (SAGE2, SAGE3, KITCHEN)), extra          # Flash takes longer, and the estimate says so
print("other attention: right")
