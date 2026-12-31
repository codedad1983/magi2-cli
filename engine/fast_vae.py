"""ComfyUI's Wan 2.2 VAE, computed faster: the same weights and the same steps, one latent frame after the other, with 8-bit or 16-bit convolutions from cudnn.py and the parts between
them in one pass each (kernels/wan_vae.cu). Channels last everywhere: [frames, height, width, channels]."""
import contextlib
import logging
import os

import torch
import torch.nn.functional as F

from . import cu, cudnn

log = logging.getLogger("MAGI-2 Home")
H16, E4M3, MOST = torch.float16, torch.float8_e4m3fn, 448.
WEIGHTS, READ = 1.3e9, 4000                                # bytes on the card: of the weights, and per dot while encoding four pictures
WAYS = ("auto", "fast", "same as before")
_convs, _kernels, _said, _broken, _want = {}, {}, [], [], []


@contextlib.contextmanager
def way(name):
    """What a node's setting asks for, one of WAYS."""
    _want.append(name)
    try:
        yield
    finally:
        _want.pop()


def tools(device):
    """(convolutions, kernels) of this card."""
    i = torch.device(device).index
    i = torch.cuda.current_device() if i is None else i
    if i not in _convs:
        name = {(8, 0): "wan_vae.sm80.cubin", (8, 6): "wan_vae.sm86.cubin", (8, 9): "wan_vae.sm89.cubin", (9, 0): "wan_vae.sm90.cubin"}.get(torch.cuda.get_device_capability(i), "wan_vae.cubin")
        with torch.cuda.device(i), open(os.path.join(os.path.dirname(__file__), name), "rb") as f:
            _kernels[i], _convs[i] = cu.Module(f.read()), cudnn.Convs()
    return _convs[i], _kernels[i]


def of(vae):
    """Whether this VAE is computed this way on this card. auto: on RTX 50 and newer; fast: also on RTX 30 and 40. Whatever has no such setting, such as encoding, keeps ComfyUI's own way, because the clip itself would change.
    MAGI2_FAST_VAE in the environment: 1 for these too, 0 nowhere."""
    env = os.environ.get("MAGI2_FAST_VAE")
    want = WAYS[2] if env == "0" else _want[-1] if _want else WAYS[1] if env == "1" else WAYS[2]
    if _broken or want == WAYS[2]:
        return False
    try:
        from comfy.ldm.wan.vae2_2 import WanVAE
        model = vae.first_stage_model
        if type(model) is not WanVAE or model.patch_size != 2 or (model.decoder.conv1.out_channels, model.encoder.conv1.out_channels) != (1024, 160) or any(getattr(vae, "seamless_tiling", ())):
            return False
        if vae.device.type != "cuda":
            return False
        chip = torch.cuda.get_device_capability(vae.device)
        if chip < ((12, 0) if want == WAYS[0] else (8, 0)):
            return False
        with torch.cuda.device(vae.device):
            return tools(vae.device)[0].can("float")
    except (ImportError, AttributeError, OSError, RuntimeError) as e:
        if not _said:
            _said.append(log.info("ComfyUI's own way of decoding is used: %s", e))
        return False


def failed(e):
    """After an error: ComfyUI's own way from now on, or for this clip if only the card was full."""
    from .settings import card_was_full
    if card_was_full(e):
        return log.info("The card is too full for the faster decoding, so ComfyUI's own way does it this time: %s", e)
    _broken.append(1)
    log.warning("The faster decoding stopped with an error, so ComfyUI's own way takes over: %s: %s", type(e).__name__, e)


def rest():
    """Gives the card back what is left after the last picture."""
    for one in _convs.values():
        one.rest()
    torch.cuda.empty_cache()


@contextlib.contextmanager
def used():
    """Around decoding: rest() at the end, also after Stop or an error."""
    try:
        yield
    finally:
        if any(one.work is not None for one in _convs.values()):
            rest()


class _Conv:
    """Doesn't know its decoder: a circle would keep the weights, 0.6 GB, on the card until Python tidies up."""
    def __init__(self, at, w, b, how, pad=None, stride=None, peak=32.):
        n = w.ndim - 2
        self.convs, self.n, self.pad, self.stride, self.scale, self.inv = at.convs, n, pad or ([0, w.shape[3] // 2, w.shape[4] // 2] if n == 3 else [0, 0]), stride or [1] * n, None, None
        form, w, b = torch.channels_last_3d if n == 3 else torch.channels_last, w.to(at.device).float(), b.to(at.device).float().contiguous()
        self.how = how if w.shape[0] % 8 == 0 and w.shape[1] % 8 == 0 else "torch"            # the first and the last one have 12 channels
        if self.how == "fp8":
            each = w.abs().amax((1, 2, 3, 4)).clamp(min=1e-6) / MOST                          # every channel of the result gets its own scale
            w = (w / each.view(-1, 1, 1, 1, 1)).clamp(-MOST, MOST).to(E4M3)
            self.scale, self.inv, self.b = (each * (peak / MOST)).contiguous(), torch.full((w.shape[1],), MOST / peak, device=at.device), b
        else:
            w, self.b = w.to(H16), b.to(H16)
        self.w = w.contiguous(memory_format=form)

    def __call__(self, x):
        """[T, H, W, C] -> [T', H', W', C'] with 16 bits."""
        if self.n == 3:
            x = x.permute(3, 0, 1, 2)[None]
            if self.how == "torch":
                return F.conv3d(x, self.w, self.b, stride=self.stride, padding=self.pad)[0].permute(1, 2, 3, 0).contiguous()
            return self.convs(self.how, x, self.w, self.b, self.pad, self.stride, self.scale)[0].permute(1, 2, 3, 0)
        return self.convs(self.how, x.permute(0, 3, 1, 2), self.w, self.b, self.pad, self.stride).permute(0, 2, 3, 1)


class _Half:
    """What the decoder and the encoder share."""
    def __init__(self, model, device, eight, part):
        self.device = torch.device(device)
        self.convs, self.k = tools(device)
        self.half, self.eight = "half" if self.convs.can("half") else "float", eight and torch.cuda.get_device_capability(device) >= (12, 0) and self.convs.can("fp8")        # an RTX 40 can do it too, but more slowly than ComfyUI's way
        self.W = {k[len(part):]: v for k, v in model.state_dict().items() if k.startswith(part)}
        self.kept, self.n = {}, 0

    def conv(self, name, how="float", **more):
        return _Conv(self, self.W[name + ".weight"], self.W[name + ".bias"], how, **more)

    def gamma(self, name):
        return self.W[name + ".gamma"].float().flatten().to(self.device).contiguous()

    def block(self, name, eight):
        g, how = [self.gamma(name + f".residual.{i}") for i in (0, 3)], "fp8" if eight and self.eight else self.half
        c = [self.conv(name + f".residual.{i}", how, peak=max(32., 16 * x.abs().max().item())) for i, x in zip((2, 6), g)]
        return g[0], c[0], g[1], c[1], self.conv(name + ".shortcut") if name + ".shortcut.weight" in self.W else None

    def middle(self, eight=False):
        self.mid = self.block("middle.0", eight), self.block("middle.2", eight)
        self.att, self.qkv, self.proj = self.gamma("middle.1.norm"), *([self.W[f"middle.1.{n}.weight"].flatten(1).to(self.device, H16), self.W[f"middle.1.{n}.bias"].to(self.device, H16)] for n in ("to_qkv", "proj"))

    def new(self, *shape, dtype=H16):
        return torch.empty(shape, device=self.device, dtype=dtype)

    def norm(self, a, b=None, sum_=None, out=None, gamma=None, inv=None, shape=None, up=False, before=0):
        """a + b -> sum_; its norm, with SiLU where `before` leaves room for the past -> out."""
        T, H, W, C = shape or a.shape
        self.k(f"norm_{C}_{8 if inv is not None else 16}", -(-T * H * W * {160: 4, 256: 32, 320: 8, 512: 32, 640: 16, 1024: 32}[C] // 256), 256, 0, a, b, sum_, out, gamma, inv, T, H, W, before, int(before > 0), int(up))

    def past(self, x, n=2):
        """The convolutions look back in time: the last frames of the piece before go in front of this one."""
        old, self.n = self.kept.get(self.n), self.n + 1
        if old is None:
            x[:n].zero_()
            self.kept[self.n - 1] = x[-n:].clone()
        else:
            x[:n].copy_(old)
            old.copy_(x[-n:])

    def res(self, a, b, r, shape=None):
        """One block: a + b is its input. Returns the result as two parts that are still to be added, and the input."""
        g1, c1, g2, c2, short = r
        T, H, W, C = shape or a.shape
        x, whole = self.new(T + 2, H, W, C, dtype=E4M3 if c1.how == "fp8" else H16), a if b is None else b
        self.norm(a, b, b, x, g1, c1.inv, (T, H, W, C), shape is not None, 2)
        self.past(x)
        side, h = whole if short is None else short(whole), c1(x)
        x = self.new(h.shape[0] + 2, *h.shape[1:], dtype=E4M3 if c2.how == "fp8" else H16)
        self.norm(h, None, None, x, g2, c2.inv, before=2)
        del h
        self.past(x)
        return c2(x), side, whole

    def attention(self, a, b):
        self.norm(a, b, b)
        T, H, W, C = b.shape
        x = self.new(T, H, W, C)
        self.norm(b, None, None, x, self.att)
        q, k, v = F.linear(x.view(T, 1, H * W, C), *self.qkv).chunk(3, -1)
        return F.linear(F.scaled_dot_product_attention(q, k, v), *self.proj).view(T, H, W, C).contiguous()

    def glue(self, name, count, *args):
        self.k(name, -(-count // 256), 256, 0, *args)

    def pad(self, x, y, parts, top, left):
        T, H, W, C = x.shape
        self.glue("pad2", y.numel() // 8, x, y, y.numel() // 8, H, W, C // parts, parts, 0, top, left, y.shape[1], y.shape[2])
        return y


class Decoder(_Half):
    def __init__(self, model, device, eight=True, careful=False):
        """careful: the last block, at full size, keeps 16 bits."""
        super().__init__(model, device, eight, "decoder.")
        self.first = model.conv2.weight.detach().flatten(1).to(self.device).float(), model.conv2.bias.detach().to(self.device).float()
        self.start, self.end, self.end_gamma = self.conv("conv1"), self.conv("head.2"), self.gamma("head.0")
        self.middle(not careful)
        self.levels = []
        for i in range(4):
            n, up = f"upsamples.{i}.upsamples", None
            if i < 3:
                w, b, two = self.W[n + ".3.resample.1.weight"].to(self.device).float(), self.W[n + ".3.resample.1.bias"].to(self.device), ((slice(0, 1), slice(1, 3)), (slice(0, 2), slice(2, 3)))
                w = torch.cat([torch.stack([torch.stack([w[:, :, y, x].sum((2, 3)) for x in two[qx]], -1) for y in two[qy]], -2) for qy in (0, 1) for qx in (0, 1)])      # enlarging and 3 x 3 in one 2 x 2
                up = self.conv(n + ".3.time_conv") if n + ".3.time_conv.weight" in self.W else None, _Conv(self, w, b.repeat(4), self.half)
            self.levels.append(([self.block(f"{n}.{j}", not careful or i and (i, j) != (3, 2)) for j in range(3)], up))
        del self.W

    def _piece(self, z):
        start, self.n = not self.kept, 0
        x = self.new(z.shape[0] + 2, *z.shape[1:])
        x[2:].copy_(z)
        self.past(x)
        a, b, _ = self.res(self.start(x), None, self.mid[0])
        a, b, _ = self.res(self.attention(a, b), b, self.mid[1])
        shape = None
        for blocks, up in self.levels:
            side = None
            for i, r in enumerate(blocks):
                a, b, whole = self.res(a, b, r, shape)
                shape = None
                if i == 0 and up:
                    T, H, W, C = whole.shape
                    out, times = up[1].w.shape[0] // 4, 2 if up[0] else 1
                    drop = int(start and times == 2)
                    side = self.new(T * times - drop, 2 * H, 2 * W, out)
                    self.glue("dup", side.numel() // 8, whole, side, side.numel() // 8, H, W, out, times, drop, int(out != C))
                del whole
            if not up:
                break
            self.norm(a, b, b)
            x, parts = b, 1
            del a, b
            if up[0] and start:
                self.n += 1
            elif up[0]:
                t = self.new(x.shape[0] + 2, *x.shape[1:])
                t[2:].copy_(x)
                self.past(t)
                x, parts = up[0](t), 2
                del t
            T, H, W, C = x.shape
            a = up[1](self.pad(x, self.new(T * parts, H + 2, W + 2, C // parts), parts, 1, 1))
            del x
            b, shape = side, tuple(side.shape)
        x = self.new(a.shape[0] + 2, *a.shape[1:])
        self.norm(a, b, None, x, self.end_gamma, before=2)
        del a, b
        self.past(x)
        return self.end(x)

    @torch.inference_mode()
    def stream(self, z, dtype=torch.float32, at_once=1):
        """[1, 48, T, h, w] -> the frames in pieces, first 1, then 4 per latent frame, [frames, H, W, 3] from 0 to 1, on the card."""
        z = F.linear(z[0].to(self.device).float().permute(1, 2, 3, 0), *self.first).to(H16).contiguous()
        self.kept, at = {}, 0
        try:
            while at < len(z):
                n = min(at_once, len(z) - at) if at else 1
                x = self._piece(z[at:at + n])
                at += n
                out = self.new(x.shape[0], 2 * x.shape[1], 2 * x.shape[2], 3, dtype=dtype)
                self.glue(f"rgb_{32 if dtype == torch.float32 else 16}", x.numel() // 12, x, out, x.numel() // 12, x.shape[2])
                del x
                yield out
        finally:
            self.kept = {}


class Encoder(_Half):
    def __init__(self, model, device, eight=True):
        super().__init__(model, device, eight, "encoder.")
        self.W |= {"last.weight": model.conv1.weight.detach()[:48], "last.bias": model.conv1.bias.detach()[:48]}
        self.start, self.head, self.last, self.end_gamma, self.levels = self.conv("conv1"), self.conv("head.2"), self.conv("last"), self.gamma("head.0"), []
        self.middle()
        for i in range(4):
            n = f"downsamples.{i}.downsamples"
            self.levels.append((self.block(n + ".0", i < 3), self.block(n + ".1", i < 3), self.conv(n + ".2.resample.1", self.half, stride=[2, 2], pad=[0, 0]) if i < 3 else None,
                                self.conv(n + ".2.time_conv", stride=[2, 1, 1], pad=[0, 0, 0]) if i in (1, 2) else None))
        del self.W

    def _piece(self, x):
        start, self.n = not self.kept, 0
        t = self.new(x.shape[0] + 2, *x.shape[1:])
        t[2:].copy_(x)
        self.past(t)
        a, b = self.start(t), None
        for r0, r1, down, time in self.levels:
            if b is not None:
                self.norm(a, b, b)
            x = a if b is None else b
            T, H, W, C = x.shape
            pair, lead = time is not None, time is not None and start
            if down:
                side = self.new((T + lead) // 2 if pair else T, H // 2, W // 2, C * (2 if pair else 1))
                self.glue("avg2", side.numel() // (16 if pair else 8), x, side, side.numel() // (16 if pair else 8), H, W, C, int(pair), int(lead))
            else:
                side = x.clone()
            a, b, _ = self.res(x, None, r0)
            a, b, _ = self.res(a, b, r1)
            del x, _
            self.norm(a, b, b)
            a = b
            if down:
                a = down(self.pad(b, self.new(T, H + 1, W + 1, b.shape[3]), 1, 0, 0))
                if time:
                    t = self.new(a.shape[0] + 1, *a.shape[1:])
                    t[1:].copy_(a)
                    self.past(t, 1)
                    a = (torch.cat((a[:1], time(t[1:]))) if len(a) > 1 else a) if start else time(t)
            b = side
        a, b, _ = self.res(a, b, self.mid[0])
        a, b, _ = self.res(self.attention(a, b), b, self.mid[1])
        x = self.new(a.shape[0] + 2, *a.shape[1:])
        self.norm(a, b, None, x, self.end_gamma, before=2)
        del a, b, _
        self.past(x)
        return self.last(self.head(x))

    def reset(self):
        self.kept = {}

    @torch.inference_mode()
    def __call__(self, x):
        """The next frames, [n, H, W, 3] from 0 to 1: first 1 (or 1 + 4k), then 4k. Returns their latent frames, [48, k, h, w]."""
        x = (x.to(self.device).float() * 2 - 1).to(H16)
        n, H, W = x.shape[:3]
        return self._piece(x.view(n, H // 2, 2, W // 2, 2, 3).permute(0, 1, 3, 5, 4, 2).reshape(n, H // 2, W // 2, 12).contiguous()).float().permute(3, 0, 1, 2)
