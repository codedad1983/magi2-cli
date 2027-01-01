"""A clip over 30 s in one go: what its prompt says about time.

MAGI-2 learned clips of up to 30 s, so rope() in layout.py tells it a longer one as if it took 30 s. The prompt has to say the same: 'SHOT 7 (30.0s-35.0s)' of a clip of 60 s reaches the model as 15.0s-17.5s.
The text that the user wrote, sees and saves stays as it is, and so do words in quotation marks: somebody says them."""
import os
import re

LONG, KNOWN = 30.5, 30.                                              # seconds: from where on, and what MAGI-2 learned. The same as in layout.py
EARLY = 10.                                                          # a prompt whose times begin later than this belongs to a piece of a longer film: it stays as it is

NUMBER = r"\d{1,3}(?:[.,]\d{1,2})?"
UNIT = r"(?:(?:s|[Ss]ecs?|[Ss]econds?|[Ss]ek|[Ss]ekunden?|[Ss]econdes?|[Ss]egundos?|[Ss]econdi)(?![\w'’])|秒|초)"
ALONE = r"(?<![\w.,/'’])(?<!\d:)"                                    # not part of 1/50 s, f2.8 or 16:9
TO = r"[ \u00a0]?(?:-|–|—|~|→|to|and|bis|à)[ \u00a0]?"
ONE = re.compile(rf"{ALONE}({NUMBER})([ \u00a0]?|-(?=[Ss]e))({UNIT})")                                      # 5.0s, 5 s, 60 seconds, 60-second
FIRST = re.compile(rf"{ALONE}({NUMBER})(?={TO}{NUMBER}[ \u00a0]?{UNIT})")                                   # the 5 of 5-10 s
CLOCK = re.compile(r"(?<![\w.,/])(?<!\d:)(\d{1,2}):([0-5]\d(?:[.,]\d{1,2})?)(?![\w:]|[ \u00a0]?(?:[ap]\.?m\b|o'clock|Uhr))", re.I)
MINUTES = re.compile(rf"({NUMBER})[ \u00a0]?min(?:ute)?s?\b(?:[ ,]*(?:and )?({NUMBER})[ \u00a0]?{UNIT})?")
SAID = re.compile(r'"[^"\n]*"|“[^”\n]*”|„[^“”\n]*[“”]|«[^»\n]*»|»[^«\n]*«|「[^」\n]*」|『[^』\n]*』|^text:.*$', re.M)      # text: the spoken words in the form of Sand.ai's prompt helper

LABEL = (r"(?:shot|scene|cut|clip|part|beat|segment|act|take|time(?:stamp)?(?:_range)?|szene|einstellung|plan|scène|toma|escena|cena|scena|inquadratura|镜头|場景|场景|カット|シーン|장면)")
SIGNS = r"[\s\-–—*•#>_:：|.,)]*"
PLACE = re.compile(rf"{SIGNS}(?:{LABEL}[ _]*\d*)?{SIGNS}(?:(?:at|from)\s)?$|.*[(\[{{|（【]\s*(?:(?:at|from)\s)?$|.*\b(?:at|from|until|till)\s$", re.I)       # where a time stands that parts the clip
LENGTH = re.compile(r"[\s\-–—*•#>_]*(?:(?:total|full|clip|video)\s)?(?:duration|length|running time|runtime|dauer|länge|durée|duración|duração|durata|时长|時長|長さ|길이)[*_]*\s*[:：=]?[*_]*\s*(?:about |approximately |approx\.? |ca\.? |~)?$", re.I)
PROSE = re.compile(r"\b(?:for|about|around|another|nearly|almost|over|under|some|within|after|every|of)\s$", re.I)                             # 'he waits for 30-40 seconds'
AMOUNT = re.compile(r"\b(?:at|from|until|till|for|after|by|before|about|around|within|another|every)\s$", re.I)                                 # 'after 10s', but not 'in his 60s'


class Timed(str):
    """A prompt whose clip has a known length: a scene of 'Scenes' says '0.0s-5.0s' for itself, or names the times of the whole film."""
    def __new__(cls, text, seconds):
        self = super().__new__(cls, text)
        self.seconds = seconds
        return self


def _number(text):
    return float(text.replace(",", "."))


def _like(value, text):
    """A number written as the one before: 5.0 -> 2.5, 5 -> 2.5, 60 -> 30, 5,0 -> 2,5"""
    new = f"{value:.1f}"
    new = new if re.search("[.,]", text) else new.removesuffix(".0")
    return new.replace(".", ",") if "," in text else new


def _clock(value, m):
    minutes, seconds = divmod(round(value, 1), 60)
    after = _like(seconds, m[2])
    return f"{int(minutes):0{len(m[1])}}:{'0' * (seconds < 10)}{after}"


def _times(text):
    """[(start, end, seconds, how the new one is written, whether it parts the clip, whether it is the length)], from the beginning of the text to its end"""
    said, found = [m.span() for m in SAID.finditer(text)], []
    before = lambda at: text[text.rfind("\n", 0, at) + 1:at]
    heard = lambda at: any(a <= at < b for a, b in said)
    length = lambda at: bool(LENGTH.match(before(at)))

    clocks = [m for m in CLOCK.finditer(text) if not heard(m.start()) and m[0] not in ("9:16", "09:16")]
    ranges = {m.start() for a, m in zip(clocks, clocks[1:]) if re.fullmatch(TO, text[a.end():m.start()])}
    clocks = [m for m in clocks if m.start() in ranges or length(m.start()) or PLACE.match(before(m.start()))]
    if any(int(m[1]) == 0 for m in clocks if not length(m.start())) or any(length(m.start()) for m in clocks):              # else they are times of day
        found += [(*m.span(), int(m[1]) * 60 + _number(m[2]), lambda v, m=m: _clock(v, m), not length(m.start()), length(m.start())) for m in clocks]

    for m in MINUTES.finditer(text):
        if not heard(m.start()) and length(m.start()):
            found.append((*m.span(), _number(m[1]) * 60 + _number(m[2] or "0"), lambda v: f"{_like(v, '1')} seconds", False, True))
    for m in re.finditer(rf"^duration:({NUMBER})$", text, re.M):     # Sand.ai's prompt helper
        found.append((*m.span(1), _number(m[1]), lambda v, m=m: _like(v, m[1]), False, True))
    taken = [(a, b) for a, b, *_ in found]

    some = [(m, True) for m in ONE.finditer(text)] + [(m, False) for m in FIRST.finditer(text)]
    some = sorted((x for x in some if not heard(x[0].start()) and not any(a <= x[0].start() < b for a, b in taken)), key=lambda x: x[0].start())
    last = None
    for i, (m, unit) in enumerate(some):
        line = before(m.start())
        if not unit and re.search(rf"(?:\b{LABEL}|\bno\.?|\bnumber|#)\s*$", line, re.I):
            continue                                                 # 'SHOT 3 - 5s': the 3 is no time
        to = i + 1 < len(some) and re.fullmatch(TO, text[m.end():some[i + 1][0].start()])                                   # a range begins or ends here
        since = i and re.fullmatch(TO, text[some[i - 1][0].end():m.start()])
        start = before(some[i - 1][0].start()) if since else line
        whole, value = length(m.start()), _number(m[1])
        ranged = bool(to or since) and not PROSE.search(start)
        decade = unit and re.fullmatch("[1-9]0", m[1]) and not m[2] and m[3] == "s" and not to and not since
        if decade and not whole:                                     # 'in his 60s', '80s disco': a time only where nothing else makes sense
            closed = re.match(r"\s*[:)\]}|\-–—]", text[m.end():])
            placed = bool(PLACE.match(line)) and bool(closed or re.search(r"\b(?:at|from|until|till)\s$", line, re.I) or last is not None and 0 < value - last <= 30)
            if not placed and not AMOUNT.search(line):
                continue
        else:
            placed = ranged or not (to or since) and bool(PLACE.match(line))
        found.append((*m.span(1), value, lambda v, m=m: _like(v, m[1]), placed and not whole, whole))
        last = value if placed else last
    return sorted(found, key=lambda x: x[0])


def told(text, seconds=None):
    """(what the model reads, the latest time in the text), or (text, None) if nothing changes. seconds: the length of the clip, if somebody knows it."""
    if os.environ.get("MAGI2_LONG_TIMES") == "0" or seconds is not None and seconds <= LONG or not isinstance(text, str):
        return text, None
    found = _times(text)
    parts, whole = [v for _, _, v, _, placed, _ in found if placed], [v for *_, v, _, _, length in found if length]
    latest = max(parts + whole, default=0.)
    if latest <= LONG or not whole and min(parts) >= EARLY:
        return text, None
    out, at = [], 0
    for a, b, value, write, *_ in found:
        if value <= latest and a >= at:
            out += [text[at:a], write(value * KNOWN / latest)]
            at = b
    return "".join(out) + text[at:], latest


def line(latest):
    """What the report says."""
    share = KNOWN / latest
    return f"Your prompt goes up to {latest:g} s. MAGI-2 learned clips of 30 s, so it reads the times at {'half' if abs(share - .5) < 1e-6 else f'{share:.0%}'}."
