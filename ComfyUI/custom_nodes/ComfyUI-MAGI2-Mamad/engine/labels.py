"""The names of references in a prompt. People write @Image1, <image_1>, [Image 1] or @图片1, as other tools want it; MAGI-2 knows figure_1, video_1, audio_1 and ref_1. Plain Python, without torch."""
import re

KINDS = {**dict.fromkeys(("image", "img", "picture", "pic", "photo", "figure", "fig", "图片", "图像", "图"), "figure"), **dict.fromkeys(("video", "vid", "视频"), "video"),
         **dict.fromkeys(("audio", "sound", "音频"), "audio"), **dict.fromkeys(("reference", "ref"), "ref")}
_WORD = "|".join(KINDS)                                              # the longer ones stand before their beginnings
# Letters and digits of ASCII only: Chinese has no spaces, so a name may touch the words around it
_NAME = re.compile(rf"(?<![A-Za-z0-9_@])@(?P<a>{_WORD})[ _-]?(?P<b>\d+)(?![A-Za-z0-9_])|<{{1,3}}(?P<c>{_WORD})[ _-]?(?P<d>\d+)>{{1,3}}|\[(?P<e>{_WORD})[ _-]?(?P<f>\d+)\]", re.I)
_OWN = re.compile(r"(?<![A-Za-z0-9_.@])(figure|video|audio|ref)_(\d+)(?![A-Za-z0-9_])", re.I)
OWN_REF = re.compile(r"(?<![A-Za-z0-9_.@])(ref_)(\d+)(?![A-Za-z0-9_])", re.I)
CONVERT = "auto", "off"
CONVERT_TOOLTIP = "auto: names such as <image_1>, [Image 1] or @图片1 become those that MAGI-2 knows, and the JSON of Sand.ai's prompt helper becomes headings. off: only @Image1, @Video1, @Audio1 and @Ref1, as before 2.9.0."
_MAIL = re.compile(r"\.[A-Za-z]{2}")


def _parts(m):
    """(figure, 1) of a name, or None: it is part of an e-mail address."""
    before = m.string[m.start() - 1:m.start()]
    if m["a"] and before and (before.isalnum() or before in "._%+-") and _MAIL.match(m.string, m.end()):
        return None
    word, number = next((m[a], m[b]) for a, b in ("ab", "cd", "ef") if m[a])
    return KINDS[word.lower()], int(number)


def names(prompt):
    """@Image1, @Video1, @Audio1 and @Ref1 -> figure_1, video_1, audio_1 and ref_1, the names that the model knows."""
    def one(m):
        found = _parts(m)
        if not found:
            return m[0]
        space = lambda c: " " if c.isascii() and c.isalnum() else ""     # [Image 1]walks: without its brackets it needs one
        return space(prompt[m.start() - 1:m.start()]) + f"{found[0]}_{found[1]}" + space(prompt[m.end():m.end() + 1])
    return _NAME.sub(one, prompt)


def lost(prompt, groups=(), numbers=()):
    """The names in the prompt, as they were typed, that have no reference. groups: their kinds (image, video, audio), numbers: what the prompt calls each, if not 1, 2, 3."""
    count = {kind: sum(g == {"figure": "image"}.get(kind, kind) for g in groups) for kind in ("figure", "video", "audio")}
    refs, found = set(numbers or range(1, len(groups) + 1)), {}
    for m in _NAME.finditer(prompt):
        name = _parts(m)
        if name:
            found[m.start()] = m[0], *name
    for m in _OWN.finditer(prompt):
        found.setdefault(m.start(), (m[0], m[1].lower(), int(m[2])))
    return list(dict.fromkeys(typed for _, (typed, kind, n) in sorted(found.items()) if (n not in refs if kind == "ref" else not 1 <= n <= count[kind])))
