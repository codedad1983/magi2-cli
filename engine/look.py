"""The colors and the grain of one clip on another. One change for the whole clip, so that nothing flickers. Plain numpy; the node applies the table.

Colors: mean and spread of the three values of Oklab (Björn Ottosson, public domain), moved with the smallest change that gives the other clip's (Pitié and Kokaram, "The linear Monge-Kantorovitch linear color mapping for example-based color transfer", 2007).
Grain: the noise in even areas (Immerkær, "Fast noise variance estimation", 1996). It is only added, never taken away."""
import numpy as np

LMS = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566], [0.0883024619, 0.2817188376, 0.6299787005]])
LAB = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099], [0.0259040371, 0.7827717662, -0.8086757660]])
GAIN = 2.5                                                           # the most that a contrast or a color is spread or pressed: a grey wall is no reason to paint a clip grey
FLOOR = np.diag([1e-4, 1e-5, 1e-5])                                  # so that a clip of one color divides by something
PIXELS, FRAMES, SIDE = 20000, 24, 33                                 # looked at in each frame, frames of a clip, side of the table


def lab(rgb):
    """sRGB from 0 to 1 -> Oklab"""
    rgb = np.clip(rgb, 0, 1)
    light = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
    return np.cbrt(light @ LMS.T) @ LAB.T


def rgb(lab_):
    light = (lab_ @ np.linalg.inv(LAB).T) ** 3 @ np.linalg.inv(LMS).T
    light = np.clip(light, 0, 1)
    return np.where(light <= .0031308, light * 12.92, 1.055 * light ** (1 / 2.4) - .055)


def chosen(count, most=FRAMES):
    """Which frames of a clip to look at: evenly from the first to the last."""
    return sorted({round(i * (count - 1) / max(1, most - 1)) for i in range(most)}) if count > 1 else [0]


def noise(frame):
    """Grain of a frame [H, W, 3] from 0 to 1, as the standard deviation of its brightness."""
    y = frame @ np.array([.2126, .7152, .0722])
    if min(y.shape) < 3:
        return 0.
    rows = y[:-2] - 2 * y[1:-1] + y[2:]
    return float(np.median(np.abs(rows[:, :-2] - 2 * rows[:, 1:-1] + rows[:, 2:])) / .6745 / 6)


def measured(frames):
    """(mean, spread [3, 3], grain) of frames [H, W, 3] from 0 to 1"""
    points, grain = [], []
    for frame in frames:
        frame = np.asarray(frame, dtype=np.float64)[..., :3]
        flat = frame.reshape(-1, 3)
        points.append(lab(flat[::max(1, len(flat) // PIXELS)]))
        grain.append(noise(frame))
    points = np.concatenate(points)
    return points.mean(0), np.cov(points.T, bias=True), float(np.median(grain))


def _root(m, power=.5):
    values, axes = np.linalg.eigh(m)
    return (axes * np.maximum(values, 1e-12) ** power) @ axes.T


def table(clip, like, colors=1., contrast=1., side=SIDE):
    """[side, side, side, 3], by red, green and blue: what each color of the clip becomes. colors: how far towards the other clip, 0 to 1. contrast: the same for how far light and dark, and the colors, lie apart."""
    grid = np.linspace(0, 1, side)
    points = np.stack(np.meshgrid(grid, grid, grid, indexing="ij"), -1).reshape(-1, 3)
    if not colors:
        return points.reshape(side, side, side, 3)
    (mean, spread, _), (mean2, spread2, _) = clip, like
    half, back = _root(spread + FLOOR), _root(spread + FLOOR, -.5)
    values, axes = np.linalg.eigh(back @ _root(half @ (spread2 + FLOOR) @ half) @ back)                      # symmetric: the smallest change
    move = (axes * np.clip(values, 1 / GAIN, GAIN)) @ axes.T
    move = np.eye(3) + contrast * (move - np.eye(3))
    start = lab(points)
    end = (start - mean) @ move.T + mean2
    return rgb(start + colors * (end - start)).reshape(side, side, side, 3)


def missing_grain(clip, like, strength=1.):
    """How much grain to add, as a standard deviation"""
    return strength * max(0., like[2] ** 2 - clip[2] ** 2) ** .5


def applied(frame, table_):
    """A frame through the table, with what lies between its points. For the test; the node lets torch do it."""
    n = len(table_) - 1
    at = np.clip(frame, 0, 1) * n
    low = np.minimum(at.astype(int), n - 1)
    part, out = at - low, 0
    for corner in np.ndindex(2, 2, 2):
        weight = np.prod(np.where(corner, part, 1 - part), axis=-1)[..., None]
        out = out + weight * table_[tuple(np.moveaxis(low + corner, -1, 0))]
    return out
