"""For the time estimate: what a node that begins with a finished clip gives to the sampler, from the header of the clip's file alone. It counts with the functions that make the clip."""
import math

from . import bridge, change_shape, continued, earlier, improve, seconds as part, official


def _memory(there, rate, given, W, H, value, sound, before=False):
    """Tokens of what the model sees of the old clip at a smaller size, see MAGI2HomeContinue._past() and earlier.memory()."""
    seconds = value("memory_seconds", 5.)
    k = min(round(seconds * rate / 4), math.ceil(seconds * rate) // 4 + before, math.floor((there - given) / 4 + 1e-6))
    if k < 1:
        return 0
    cells = [max(1, round(x * value("memory_scale", .5) / 16)) for x in (W, H)]
    seen = 0 if value("memory_scale", .5) <= continued.UNSEEN else (k + 1) * cells[0] * cells[1]
    return seen + (math.floor(4 * k / rate * continued.R.SOUND_HZ / 1024) if sound else 0)


def made(kind, film, after, value):
    """{"width", "height", "fps", "frames": latent frames, "strength", "past": tokens of the old clip beside the new one, "until": the part of the steps in which they count, "read": tokens that the VAE makes first}.
    film: (width, height, frames, frames per second, seconds of sound) of the clip, after: the same of the next one for 'Bridge', or None. value(name, default): a setting of the node."""
    w, h, count, fps, sound = film
    size = int(value("width", 0)), int(value("height", 0))
    out = dict(strength=1., past=0, until=1.)
    if kind in ("MAGI2HomeImprove", "MAGI2HomeChangeShape"):
        if kind == "MAGI2HomeImprove":
            W, H = continued.size_for(w, h, *size) if any(size) else improve.size_for(w, h, value("size", "as it is"))
        else:
            W, H = change_shape.layout(w, h, value("shape", "9:16"), value("size", change_shape.SAME), value("zoom", 1.), *size)[:2]
        T, out["strength"] = (count + 2) // 4 + 1, value("strength", .35 if kind == "MAGI2HomeImprove" else 1.)
        return {**out, "width": W, "height": H, "fps": next((f for f in official.RATES if abs(f - fps) < .01), fps), "frames": T, "read": T * W * H // 256}
    if kind == "MAGI2HomeChangeSeconds":
        a = part.window(count, fps, value("start", 2.), value("end", 3.5), value("seen_seconds", 3.), value("model_fps", 0.))
        W, H = part.size_for(w, h, *size) if any(size) or w * h > 1280 * 720 else (max(16, math.ceil(x / 16) * 16) for x in (w, h))
        return {**out, "width": W, "height": H, "fps": a.fps, "frames": a.T, "read": a.T * W * H // 256}
    new, seen = value("seconds", 3. if kind == "MAGI2HomeBridge" else 5.), value("seen_seconds", 0.)
    W, H, rate, given, _, T = continued.shape(w, h, count, fps, new, seen, *size, value("model_fps", 0.))
    there = count if max(fps / rate, rate / fps) < continued.NEAR else count / fps * rate         # frames of the old clip, at the model's rate
    first, before = (given + 3) // 4, False
    if kind == "MAGI2HomeBridge":
        w, h, count, fps, _ = after or film
        first = 1 + max(1, min(round(value("next_seconds", 1.) * rate / 4), math.ceil(count / fps * rate / 4)))
        T, given = first + max(1, round(new * rate / 4)), 1
    elif value("where", "after") == "before":
        before = True
        _, _, first, T = earlier.lengths(new, rate, seen, count / fps * rate)
        given = 4 * first
    if kind == "MAGI2HomeContinue":
        out["until"] = value("memory_until", 1.)
    out["past"] = _memory(there, rate, given, W, H, value, sound, before)
    return {**out, "width": W, "height": H, "fps": rate, "frames": T, "read": first * W * H // 256 + out["past"]}
