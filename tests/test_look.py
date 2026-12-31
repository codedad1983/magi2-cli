"""'MAGI-2 Home Match Look', its calculation. python tests/test_look.py, needs only numpy"""
import importlib.util, os
import numpy as np
spec = importlib.util.spec_from_file_location("look", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "engine/look.py"))
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
r = np.random.default_rng(1)
points = r.random((5000, 3)); assert np.abs(L.rgb(L.lab(points)) - points).max() < 1e-6
assert np.abs(L.lab(np.ones((1, 3))) - [1, 0, 0]).max() < 1e-3                                      # white is white

y, x = np.mgrid[0:120, 0:200] / 200
scene = np.stack([.3 + .5 * x, .35 + .4 * y, .5 - .3 * x], -1)                                      # one place, and the same one warmer, darker, with less contrast
warm = np.clip(scene * [.9, .7, .5] * .8 + .1, 0, 1)
a, b = L.measured([scene]), L.measured([warm])
same = L.table(a, a); assert np.abs(L.applied(points, same) - points).max() < 2e-3                    # a clip like itself stays
assert np.abs(L.applied(points, L.table(a, b, 0.)) - points).max() < 1e-9                             # 0: nothing changes
made = L.applied(scene, L.table(a, b))
apart = lambda one: np.abs(L.measured([one])[0] - b[0]).max()
assert apart(made) < .01 < .05 < apart(scene), (apart(made), apart(scene))
assert np.abs(made - warm).mean() < .25 * np.abs(scene - warm).mean(), (np.abs(made - warm).mean(), np.abs(scene - warm).mean())
half = L.applied(scene, L.table(a, b, .5)); assert apart(made) < apart(half) < apart(scene)

flat = L.measured([np.full((60, 60, 3), .5)])                                                        # one color, on either side: no division by zero, and no clip without contrast
for one, other in ((a, flat), (flat, a), (flat, flat)):
    t = L.table(one, other); assert np.isfinite(t).all() and t.min() >= 0 and t.max() <= 1
grey = L.applied(scene, L.table(a, flat)); assert grey.std() > scene.std() / 4
line = L.table(a, flat)[range(L.SIDE), range(L.SIDE), range(L.SIDE)].mean(-1); assert (np.diff(line) >= -1e-9).all()            # lighter stays lighter

for sigma in (.01, .03):                                                                             # grain: found, and as much added as is missing
    rough = scene + r.normal(0, sigma, (120, 200, 1)); assert abs(L.noise(rough) - sigma) < .15 * sigma, (sigma, L.noise(rough))
    more = L.missing_grain(a, L.measured([rough])); assert abs(more - sigma) < .15 * sigma
    assert L.missing_grain(L.measured([rough]), a) == 0                                              # never taken away
assert L.noise(scene) < 1e-3 and L.noise(np.zeros((2, 2, 3))) == 0
assert L.chosen(1) == [0] and L.chosen(3) == [0, 1, 2] and L.chosen(750)[0] == 0 and L.chosen(750)[-1] == 749 and len(L.chosen(750)) == L.FRAMES
print("ok")
