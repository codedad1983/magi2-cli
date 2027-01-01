"""Fewer tokens for reference pictures and videos: those that look like their neighbours stay out. The clip itself and all sounds keep every token.

kept() chooses the tokens of one reference and returns their numbers. rows() and positions() use the same numbers, so every token that stays keeps its position."""
import numpy as np
import torch

ALMOST_ZERO = 1e-6                                         # a token without any content


def kept(latent, share, box=None):
    """The numbers of the tokens that stay, in order, or None if all do.
    latent: [48, T, H, W]. share: how much may go, 0 to 1. box: (top, bottom, left, right) of the picture inside its black border, in tokens."""
    if not 0 <= share < 1:
        raise ValueError(f"leave_out must be at least 0 and less than 1, not {share:g}.")
    frames, rows, columns = latent.shape[1:]
    total = frames * rows * columns
    if share == 0 or total == 1:
        return None
    target = max(1, round(total * (1 - share)))
    stay = np.ones((frames, rows, columns), dtype=bool)
    if box is not None:
        top, bottom, left, right = box
        stay[:] = False
        stay[:, top:bottom, left:right] = True
    looks = latent.detach().float().cpu().numpy().transpose(1, 2, 3, 0)
    length = np.linalg.norm(looks, axis=-1)
    empty = length < ALMOST_ZERO
    direction = looks / np.maximum(length, ALMOST_ZERO)[..., None]
    if frames > 1 and stay.sum() > target:
        _same_as_before(direction, empty, stay, share, target)
    if rows * columns > 1 and stay.sum() > target:
        _same_as_beside(looks, direction, empty, stay, share, target)
    if stay.all():
        return None
    return torch.from_numpy(np.flatnonzero(stay))


def _alike(a, b, a_empty, b_empty):
    """1: the same look. Two empty tokens are the same too."""
    return np.where(a_empty & b_empty, 1., (a * b).sum(-1))


def _compare_with_last(direction, empty, stay, limit):
    """Goes through the frames of a video. A token is a repeat if it looks like the last one in its place that was not a repeat, so slow changes are not lost.
    Returns which ones are, and how alike each is."""
    repeat = np.zeros_like(stay)
    alike = np.full(stay.shape, -1., np.float32)
    last = direction[0].copy()
    last_empty = empty[0].copy()
    for t in range(1, len(direction)):
        alike[t] = _alike(direction[t], last, empty[t], last_empty)
        repeat[t] = stay[t] & (alike[t] >= limit)
        new = ~repeat[t]
        last[new] = direction[t][new]
        last_empty[new] = empty[t][new]
    return repeat, alike


def _same_as_before(direction, empty, stay, share, target):
    """Leaves out what a video repeats from frame to frame. The first frame stays."""
    too_many = int(stay.sum()) - target
    low = max(.75, .94 - .25 * share)
    repeat, alike = _compare_with_last(direction, empty, stay, low)
    if repeat.sum() <= too_many:
        stay &= ~repeat
        return
    high = 1.00001                                         # above it nothing is a repeat
    enough = np.zeros_like(stay)
    for _ in range(8):                                     # halves the range until the limit fits the number
        middle = (low + high) / 2
        found, how_alike = _compare_with_last(direction, empty, stay, middle)
        if found.sum() <= too_many:
            high = middle
            enough = found
        else:
            low = middle
            repeat = found
            alike = how_alike
    stay &= ~enough
    _leave_out(stay, repeat & stay, -alike, target)        # what is still missing: the most alike first


def _same_as_beside(looks, direction, empty, stay, share, target):
    """Leaves out smooth areas: tokens that look like all of their neighbours. Edges and details stay, and so does a loose grid of every area."""
    frames, rows, columns = stay.shape
    least = np.ones(stay.shape, np.float32)                # how alike the most different neighbour is
    change = np.zeros(stay.shape, np.float32)
    neighbours = np.zeros(stay.shape, np.float32)
    below = np.s_[:, :-1], np.s_[:, 1:]
    beside = np.s_[:, :, :-1], np.s_[:, :, 1:]
    for one, other in (below, beside):
        alike = _alike(direction[one], direction[other], empty[one], empty[other])
        step = np.linalg.norm(looks[one] - looks[other], axis=-1)
        for side in (one, other):
            least[side] = np.minimum(least[side], alike)
            change[side] += step
            neighbours[side] += 1
    change /= np.maximum(neighbours, 1)
    strong = np.percentile(change.reshape(frames, -1), 95, axis=1)
    change /= np.maximum(strong, ALMOST_ZERO)[:, None, None]
    detail = change + 2 * (1 - least) + .05 * _grid(rows, columns)
    if frames > 1:
        detail[0] += .25                                   # the first frame of a video shows what the others repeat
    limit = max(.55, .9 - .45 * share)
    _leave_out(stay, stay & (least >= limit), detail, target)


def _grid(rows, columns):
    """0 to 3: between equal tokens, the lowest go first. A 3 is left on every fourth row and column."""
    y = np.arange(rows)[:, None]
    x = np.arange(columns)[None]
    order = np.full((rows, columns), 3., np.float32)
    order[(y % 4 >= 2) | (x % 4 >= 2)] = 2
    order[(y + x) % 2 == 1] = 1
    order[(y % 2 == 1) & (x % 2 == 1)] = 0
    return order


def _leave_out(stay, may_go, order, target):
    """Takes tokens out until `target` are left, the lowest `order` first."""
    too_many = max(0, int(stay.sum()) - target)
    numbers = np.flatnonzero(may_go)
    first = np.argsort(order.reshape(-1)[numbers], kind="stable")[:too_many]
    stay.reshape(-1)[numbers[first]] = False


# ---- in the clip

def _pictures_and_videos(refs):
    """Every one with the numbers of its tokens that stay, or None."""
    looks = [*refs.images, *refs.videos]
    return list(zip(looks, getattr(refs, "keep", None) or [None] * len(looks)))


def count(refs):
    """How many tokens of the pictures and videos stay."""
    return sum(x[0].numel() if stay is None else len(stay) for x, stay in _pictures_and_videos(refs))


def last(refs):
    """How many tokens of the last video stay."""
    x, stay = _pictures_and_videos(refs)[-1]
    return x[0].numel() if stay is None else len(stay)


def rows(refs, tokens):
    """The tokens that stay, one tensor for each picture and video. tokens: makes [T * H * W, 48] of a latent."""
    return [tokens(x) if stay is None else tokens(x)[stay] for x, stay in _pictures_and_videos(refs)]


def positions(rope, refs, at):
    """Without the positions of the tokens that are left out. at: where those of the references begin."""
    if refs is None or not getattr(refs, "keep", None):
        return rope
    parts = [rope[:at]]
    for x, stay in _pictures_and_videos(refs):
        end = at + x[0].numel()
        parts.append(rope[at:end] if stay is None else rope[at:end][stay])
        at = end
    parts.append(rope[at:])
    return torch.cat(parts)


def fits(refs):
    """Whether the numbers belong to these pictures and videos."""
    keep = getattr(refs, "keep", None)
    if keep is None:
        return True
    looks = [*refs.images, *refs.videos]
    heard = len(looks) - 1 if getattr(refs, "before", None) is not None else None    # of the old clip, the model may hear the sound without seeing a picture
    return len(keep) == len(looks) and all(stay is None or _in_order(stay, x[0].numel()) or i == heard and torch.is_tensor(stay) and not len(stay) for i, (x, stay) in enumerate(zip(looks, keep)))


def _in_order(stay, total):
    if not torch.is_tensor(stay) or stay.dtype != torch.int64 or stay.ndim != 1 or not len(stay):
        return False
    return bool(stay[0] >= 0 and stay[-1] < total and (stay[1:] > stay[:-1]).all())
