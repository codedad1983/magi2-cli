"""The speed of the SSD: measured before the first clip, corrected by what the first step really read. python tests/test_speed.py"""
import json
import os
import pathlib
import sys
import tempfile
import types

ROOT = pathlib.Path(__file__).resolve().parents[1]
package = types.ModuleType("magi2_speed")
package.__path__ = [str(ROOT)]
sys.modules["magi2_speed"] = package
from magi2_speed.engine import settings as S  # noqa: E402

with tempfile.TemporaryDirectory() as folder:
    S.speeds_file = os.path.join(folder, "speeds.json")
    file = os.path.join(folder, "experts.safetensors")
    open(file, "wb").write(bytes(1000))
    index = {"files": [file]}
    path, name = S._experts_file(index)
    kept = lambda: json.load(open(S.speeds_file))[name]["gb_s"] if os.path.exists(S.speeds_file) and name in json.load(open(S.speeds_file)) else None
    gb = lambda x: x * 1e9

    # Measured in this session while the disk was busy, at 0.3 GB/s. The first step then reads 170 GB in 69 s
    S._speeds[path] = .3
    line = S.doubt_speed(index, .3, 69.2, 19.3, gb(170), gb(172))
    assert "2.5 GB/s" in line and "0.3" in line and "too long" in line, line
    assert abs(S.disk_speed(index) - 170 / 69.2) < 1e-9 and abs(kept() - 2.457) < .001, (S._speeds, kept())
    assert S.speed_day(index) is None                                # it is of today, nothing to doubt in the next clip
    assert S.doubt_speed(index, S.disk_speed(index), 69.2, 19.3, gb(170), gb(172)) is None

    # As fast as measured, or the card set the pace: nothing
    S._speeds[path] = 5.
    assert S.doubt_speed(index, 5., 10., 8., gb(51), gb(52)) is None and S.doubt_speed(index, 5., 100., 0., gb(50), gb(60)) is None and S._speeds[path] == 5.
    # Slower than measured in this session: a busy moment, not remembered. From an earlier session: measured again
    assert S.doubt_speed(index, 5., 100., 90., gb(100), gb(110)) is None and S._speeds[path] == 5.
    S._days[path] = "2026-12-01"
    line = S.doubt_speed(index, 5., 100., 90., gb(100), gb(110))
    assert "1.1 GB/s" in line and "2026-12-01" in line and path not in S._speeds and kept() is None, line
    # The user typed a speed: it stays, whatever the step says
    S._speeds.clear()
    assert S.doubt_speed(index, .3, 69.2, 19.3, gb(170), gb(172)) is None and not S._speeds
    S._speeds[path] = 7.
    assert S.doubt_speed(index, .3, 69.2, 19.3, gb(170), gb(172)) is None and S._speeds[path] == 7.
    # Nothing read, nothing measured, no real files
    assert S.doubt_speed(index, 7., 0., 0., 0, 0) is None and S.doubt_speed({}, 6., 10., 0., gb(100), gb(100)) is None
print("ok")
