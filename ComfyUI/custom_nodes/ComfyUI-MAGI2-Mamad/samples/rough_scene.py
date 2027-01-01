"""Draws samples/rough_scene.mp4: two figures of boxes on a pier, one cut, a camera that travels and then moves closer.
python samples/rough_scene.py OUT.mp4, needs NumPy and ffmpeg"""
import math
import subprocess
import sys

import numpy as np

WIDTH, HEIGHT, FPS, SECONDS, CUT = 896, 512, 25, 5.2, 2.6
LIGHT, DARK, WALL = 250, 70, 125                           # greys: the first figure, the second one, the walls
SUN = np.array([-.45, .8, -.4])


def box(middle, size, turn=0., lean=0., hinge=None):
    """Eight corners. turn: around the upright axis. lean: forwards, around `hinge`. Both in radians."""
    corners = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)]) * size + middle
    if lean:
        y, z = corners[:, 1] - hinge, corners[:, 2].copy()
        corners[:, 1] = hinge + y * math.cos(lean) - z * math.sin(lean)
        corners[:, 2] = y * math.sin(lean) + z * math.cos(lean)
    x, z = corners[:, 0].copy(), corners[:, 2].copy()
    corners[:, 0] = x * math.cos(turn) + z * math.sin(turn)
    corners[:, 2] = z * math.cos(turn) - x * math.sin(turn)
    return corners


def figure(at, turn, stride, reach, height, grey):
    """Boxes of one person. stride: how far the legs swing. reach: how far the right arm is raised, 0 to 1."""
    s = height / 1.8
    parts = [
        box([0, 1.66 * s, 0], [.2 * s, .25 * s, .22 * s], turn),
        box([0, 1.2 * s, 0], [.42 * s, .6 * s, .24 * s], turn),
        box([-.11 * s, .45 * s, 0], [.16 * s, .9 * s, .18 * s], turn, stride, .9 * s),
        box([.11 * s, .45 * s, 0], [.16 * s, .9 * s, .18 * s], turn, -stride, .9 * s),
        box([-.28 * s, 1.15 * s, 0], [.11 * s, .65 * s, .13 * s], turn, -stride * .8, 1.45 * s),
        box([.28 * s, 1.15 * s, 0], [.11 * s, .65 * s, .13 * s], turn, stride * .8 - reach * 1.1, 1.45 * s),
    ]
    return [(part + [at[0], 0, at[1]], grey) for part in parts]


def smooth(t):
    t = min(1., max(0., t))
    return t * t * (3 - 2 * t)


def scene(t):
    """Everything at second t: boxes, where the camera is, where it looks, and its focal length."""
    walk = min(t, 3.1)                                     # the light figure walks up to the dark one and stops
    x = -3.4 + walk * .85
    stride = .5 * math.sin(walk * 6.) * (1 - smooth((t - 2.8) / .3))
    offer = smooth((t - 3.3) / .8)                         # then it holds out its hand
    answer = smooth((t - 4.0) / .7)
    things = figure((x, 0), math.pi / 2, stride, offer, 1.7, LIGHT)
    things += figure((.35, 0), -math.pi / 2, 0, answer, 1.85, DARK)
    for i in range(-6, 7):
        things.append((box([i * 2.5, .4, 3.2], [2.4, .8, .5]), WALL))
        things.append((box([i * 5., 1.6, 3.9], [.18, 3.2, .18]), WALL - 25))
    if t < CUT:
        go = t / CUT
        return things, np.array([-3.0 + 1.9 * go, 1.5, -4.3]), np.array([-1.9 + 1.5 * go, 1.05, 0]), 1.15
    go = smooth((t - CUT) / (SECONDS - CUT))
    return things, np.array([-2.2 + .5 * go, 1.65, -2.5 + .5 * go]), np.array([-.05, 1.35, 0]), 1.15


SIDES = ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3))


def draw(t):
    things, eye, target, focal = scene(t)
    ahead = target - eye
    ahead = ahead / np.linalg.norm(ahead)
    right = np.cross([0, 1, 0], ahead)
    right = right / np.linalg.norm(right)
    up = np.cross(ahead, right)
    view = np.stack([right, up, ahead])
    px, py = np.meshgrid((np.arange(WIDTH) + .5 - WIDTH / 2) / (focal * HEIGHT), (HEIGHT / 2 - np.arange(HEIGHT) - .5) / (focal * HEIGHT))
    rays = px[..., None] * right + py[..., None] * up + ahead
    picture = 205 + 25 * np.clip(rays[..., 1], 0, 1)       # the sky
    far = np.full((HEIGHT, WIDTH), 1e9)
    down = rays[..., 1] < -1e-3
    away = np.where(down, -eye[1] / np.where(down, rays[..., 1], -1), 1e9)
    gx, gz = eye[0] + away * rays[..., 0], eye[2] + away * rays[..., 2]
    line = (np.abs(gx % 1 - .5) > .485) | (np.abs(gz % 1 - .5) > .485)
    ground = 150 - 25. * (line & (away < 14))
    haze = np.clip(away / 60, 0, 1)
    picture = np.where(down, ground * (1 - haze) + 205 * haze, picture)
    far = np.where(down, away, far)
    for corners, grey in things:
        seen = (corners - eye) @ view.T
        if seen[:, 2].min() < .1:
            continue
        flat = np.stack([WIDTH / 2 + seen[:, 0] / seen[:, 2] * focal * HEIGHT, HEIGHT / 2 - seen[:, 1] / seen[:, 2] * focal * HEIGHT], 1)
        for side in SIDES:
            a, b, c = corners[list(side[:3])]
            normal = np.cross(b - a, c - a)
            normal = normal / np.linalg.norm(normal)
            if normal @ (corners.mean(0) - a) > 0:
                normal = -normal
            if normal @ (eye - a) <= 0:
                continue
            shade = grey * (.78 + .22 * max(0., float(normal @ SUN)))
            for three in ((side[0], side[1], side[2]), (side[0], side[2], side[3])):
                triangle(picture, far, flat[list(three)], seen[list(three), 2], shade)
    return np.clip(picture, 0, 255).astype(np.uint8)


def triangle(picture, far, p, z, shade):
    x0, y0 = np.maximum(np.floor(p.min(0)).astype(int), 0)
    x1, y1 = np.minimum(np.ceil(p.max(0)).astype(int) + 1, (WIDTH, HEIGHT))
    if x0 >= x1 or y0 >= y1:
        return
    x, y = np.meshgrid(np.arange(x0, x1) + .5, np.arange(y0, y1) + .5)
    (ax, ay), (bx, by), (cx, cy) = p
    area = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
    if abs(area) < 1e-9:
        return
    v = ((x - ax) * (cy - ay) - (cx - ax) * (y - ay)) / area
    w = ((bx - ax) * (y - ay) - (x - ax) * (by - ay)) / area
    u = 1 - v - w
    away = 1 / np.maximum(u / z[0] + v / z[1] + w / z[2], 1e-9)
    here = (u >= 0) & (v >= 0) & (w >= 0) & (away < far[y0:y1, x0:x1])
    picture[y0:y1, x0:x1][here] = shade
    far[y0:y1, x0:x1][here] = away[here]


if __name__ == "__main__":
    ffmpeg = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "-",
                               "-pix_fmt", "yuv420p", "-crf", "20", "-map_metadata", "-1", "-movflags", "+faststart", sys.argv[1]], stdin=subprocess.PIPE)
    for i in range(round(FPS * SECONDS)):
        ffmpeg.stdin.write(draw(i / FPS).tobytes())
    ffmpeg.stdin.close()
    sys.exit(ffmpeg.wait())
