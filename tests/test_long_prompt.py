"""A clip over 30 s in one go: the times in its prompt, as MAGI-2 reads them. python tests/test_long_prompt.py"""
import os, re, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from engine import long_times as L

told = lambda text, seconds=None: L.told(text, seconds)[0]
same = lambda text, seconds=None: L.told(text, seconds) == (text, None)

# a story of 60 s, in the form of our own prompts
story = """The Last Slice
Duration: 30 seconds
Overall style: realistic comedy film, 35 mm, subtle film grain.

[Bruno]: a stout man in his 60s, bald, in a red tracksuit from the 80s.

SHOT 1 (0.0s-5.0s) | The cake
0.0s Wide shot: the four sit around the table.
2.0s Slow push-in on the slice.
3.5s Close-up of Bruno, who says: "Wait 40 seconds. Then we meet at 0:50."

SHOT 2 (5.0s-30.0s) | The end
6.5s Kofi says quickly: "That was the dog."
26.5s Wide shot: all four lift their tiny pieces and eat.
28.5s The camera rises for 1.5 seconds. Everybody laughs."""
twice = story
for a in ("Duration: 30 seconds", "(0.0s-5.0s)", "2.0s Slow", "3.5s Close", "(5.0s-30.0s)", "6.5s Kofi", "26.5s Wide", "28.5s The", "1.5 seconds"):
    assert story.count(a) == 1, a
    twice = twice.replace(a, re.sub(r"\d+(\.\d)?", lambda m: f"{float(m[0]) * 2:.1f}" if m[1] else str(int(m[0]) * 2), a))
assert twice != story and L.told(twice) == (story, 60)
assert same(story) and same(twice, 30) and same(twice, 10) and told(twice, 60) == story                 # up to 30 s, and where somebody knows that the clip is short
assert L.line(60) == "Your prompt goes up to 60 s. MAGI-2 learned clips of 30 s, so it reads the times at half." and "at 67%" in L.line(45)

# other ways of writing times
for text, wanted in {
    "0-5s: She runs.\n5-20s: She stops.\n20-60s: She laughs.": "0-2.5s: She runs.\n2.5-10s: She stops.\n10-30s: She laughs.",
    "SHOT 3 - 5s-60s: The dog runs.": "SHOT 3 - 2.5s-30s: The dog runs.",
    "**Shot 1 (0–20 s):** A yard.\n**Shot 2 (20–40 s):** A dog.": "**Shot 1 (0–15 s):** A yard.\n**Shot 2 (15–30 s):** A dog.",
    "0:00 A yard.\n0:45 A dog.\n1:00 The end.": "0:00 A yard.\n0:22.5 A dog.\n0:30 The end.",
    "[00:00-00:30] A yard. [00:30-01:00] A dog.": "[00:00-00:15] A yard. [00:15-00:30] A dog.",
    "Duration: 1 minute. At 45 seconds, the door opens.": "Duration: 30 seconds. At 22.5 seconds, the door opens.",
    "**Duration:** 60 seconds, one take. After 10s she turns, at 50s she waves.": "**Duration:** 30 seconds, one take. After 5s she turns, at 25s she waves.",
    "0,0 s bis 20,0 s: Hof.\n20,0 s bis 60,0 s: Hund.": "0,0 s bis 10,0 s: Hof.\n10,0 s bis 30,0 s: Hund.",
    "0s Yard.\n10s Dog.\n40s Cat.\n60s End.": "0s Yard.\n5s Dog.\n20s Cat.\n30s End.",
    "Duration: 45 seconds\n\nFrom 0 to 15 seconds: She runs.\n\nFrom 15 to 45 seconds: She waits.": "Duration: 30 seconds\n\nFrom 0 to 10 seconds: She runs.\n\nFrom 10 to 30 seconds: She waits.",
    "# dynamic_layer\n\nduration:60.0\ntimestamp_range:00:00.0-01:00.0\ntimestamp:00:05.0-00:09.0\ntext:Olga: Wait 45 seconds.\n": "# dynamic_layer\n\nduration:30.0\ntimestamp_range:00:00.0-00:30.0\ntimestamp:00:02.5-00:04.5\ntext:Olga: Wait 45 seconds.\n",
}.items():
    assert told(text) == wanted, (text, told(text))

# nothing to change: short clips that name long times, years, ages and times of day
for text in ("", "A woman walks along a pier.", "0.0s-2.5s She runs.\n2.5s-5.0s She waits 45 seconds beside a man in his 60s.", "80s disco look.\n0.0s-5.0s She dances.", "In the 1980s. 0-10s: a bar, 60s music.",
             "9:16, vertical.\n0:00-0:05 She runs.", "7:45 a.m., a street in Paris. The alarm clock shows 7:46.", "Shot at 1/50s, f/2.8, 24 fps, 35 mm.", "The timer (0:10) runs. She says: \"We leave in 45 seconds.\"",
             "SHOT 7 (30.0s-35.0s) The dog runs.\nSHOT 8 (35.0s-40.0s) It sits.", "He holds his breath for 30-40 seconds. 0.0s-5.0s Close-up.", "text, logo, subtitles", "She is 45. He is 60."):
    assert same(text), (text, told(text))
os.environ["MAGI2_LONG_TIMES"] = "0"
assert same(twice)
del os.environ["MAGI2_LONG_TIMES"]
assert L.told([1, 2, 3]) == ([1, 2, 3], None)                        # a text that is already split into tokens
print("ok")
