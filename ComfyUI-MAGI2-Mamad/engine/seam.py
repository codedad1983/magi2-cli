"""Where a continued clip begins: its new part gets the fine detail of the old one. Left alone, the model makes it 10 to 25% stronger from the first frame on, most of all in calm areas, and every further scene adds as much again."""
import math

import torch
import torch.nn.functional as F

WIDTHS = (.7, 1.4, 2.8, 5.6)                                         # pixels: borders between fine and coarse detail in finished pictures
PARTS = (.3, .5, .7, .85, .95, .99)                                  # weak to strong detail, each with its own factor


def bands(x):
    """Brightness of frames [n, H, W, 3] -> its detail [4, n, H, W], fine to coarse."""
    steps = [(x.float() @ x.new_tensor([.299, .587, .114]).float())[:, None]]
    for s in WIDTHS:
        r = math.ceil(3 * s)
        k = torch.exp(-torch.arange(-r, r + 1, device=x.device) ** 2 / (2 * s * s)).float()
        k = k / k.sum()
        steps.append(F.conv2d(F.conv2d(F.pad(steps[0], (r, r, r, r), mode="replicate"), k.view(1, 1, 1, -1)), k.view(1, 1, -1, 1)))
    return torch.stack([(a - b)[:, 0] for a, b in zip(steps, steps[1:])])


def levels(b):
    """How strong the weak and the strong detail of each band is: [4, 6]."""
    b = b.abs().flatten(1)
    return torch.stack([x[::max(1, len(x) // 60000)].quantile(x.new_tensor(PARTS)) for x in b]).clamp_min(1e-5)


def scaled(parts, there, factor):
    """What changes in the brightness [n, H, W] if the detail of each strength gets its factor; between two strengths, one in between."""
    change = 0
    for b, at, by in zip(parts, there, factor):
        size = b.abs()
        k = torch.bucketize(size, at).clamp(1, len(PARTS) - 1)
        t = ((size - at[k - 1]) / (at[k] - at[k - 1]).clamp_min(1e-6)).clamp(0, 1)
        change = change + b * (torch.lerp(by[k - 1], by[k], t) - 1)
    return change


def place(H, W, group):
    """Where even() computes: on the card if it has room."""
    from comfy import model_management as mm
    from .give_back import make_room
    device, need = mm.get_torch_device(), 500 * H * W * group
    make_room(mm, need + 1, device)                                  # what stays on the card for the next clip
    return device if device.type != "cpu" and mm.get_free_memory(device) > need else torch.device("cpu")


def even(old, new, fps, group=4, hold=0., fade=0., strength=1., device=None):
    """Changes the finished new frames [n, H, W, 3] in place: at the join their detail is as strong as in the last old ones. The first group gets factors of its own, frame by frame.
    fade: seconds in which the change goes back to nothing, after `hold` seconds. 0: it stays, so that the next scene doesn't begin with more detail still. Returns the factors."""
    if not len(new) or min(new.shape[1:3]) < 40:
        return None
    device = device or new.device
    small = lambda x: F.avg_pool2d(x.movedim(-1, 0)[None].float(), 8, ceil_mode=True)
    if (small(old[-1]) - small(new[0])).abs().median() > .05:        # another scene
        return None
    want, factor = levels(bands(old[-group:].to(device))), None
    for i in range(len(new)):
        share = strength if not fade else strength * min(1., max(0., 1 - (i / fps - hold) / fade))
        if not share:
            break
        part = bands(new[i:i + 1].to(device))
        if i <= group:
            some = new[i:i + (1 if i < group else group)].to(device).float()
            all_, factor = bands(some), 1.
            there = levels(all_)
            for _ in range(4):                                       # the bands overlap: what one loses, its neighbours lose too
                now = some if isinstance(factor, float) else some + scaled(all_, there, factor)[..., None]
                factor = (factor * want / levels(bands(now))).clamp(.5, 1.15)
        new[i] = (new[i].to(device).float() + share * scaled(part, there, factor)[0, ..., None]).clamp(0, 1).to(new)
    return factor


def blend(old, new, fps, fade=1.5, strength=1.):
    """Changes the finished new frames [n, H, W, 3] in place: broad areas that jump at the join, such as a sky or a road that turns a little lighter or bluer, do so over `fade` seconds instead.
    What moves has no say: large differences don't count."""
    if not len(new) or len(old) < 2:
        return
    small = lambda x: F.avg_pool2d(x.movedim(-1, 0)[None].float(), 8, ceil_mode=True)
    a, b = small(old[-1]), small(new[0])
    jump = a + (a - small(old[-2])).clamp(-.01, .01) - b             # where the old clip was heading, against where the new one begins
    if jump.abs().median() > .05:                                    # another scene
        return
    weight = (2 - jump.abs().amax(1, keepdim=True) / .04).clamp(0, 1)
    s = max(1., jump.shape[-1] / 40)
    r = math.ceil(3 * s)
    k = torch.exp(-torch.arange(-r, r + 1) ** 2 / (2 * s * s)).to(jump)
    broad = lambda x: F.conv2d(F.conv2d(x.movedim(1, 0), k.view(1, 1, 1, -1), padding=(0, r)), k.view(1, 1, -1, 1), padding=(r, 0)).movedim(0, 1)
    field = broad(jump * weight) / (broad(weight) + .1 * k.sum() ** 2)
    field = F.interpolate(field, size=(jump.shape[-2] * 8, jump.shape[-1] * 8), mode="bilinear")[0, :, :new.shape[1], :new.shape[2]].movedim(0, -1)
    for i in range(min(len(new), math.ceil(fade * fps))):
        t = (i + .5) / (fade * fps)
        new[i] = (new[i].float() + strength * field * (1 - t * t * (3 - 2 * t))).clamp(0, 1).to(new)
