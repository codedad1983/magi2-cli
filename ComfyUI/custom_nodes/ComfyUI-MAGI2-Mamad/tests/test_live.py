"""What the page hears about the SSD, the copies and the card while a clip runs. Needs neither torch nor a card. python tests/test_live.py"""
import importlib.util, json, sys, types
from pathlib import Path

spec = importlib.util.spec_from_file_location("live", Path(__file__).parents[1] / "engine" / "live.py")
live = importlib.util.module_from_spec(spec)
spec.loader.exec_module(live)
near = lambda a, b: all(abs(x - y) < 1e-6 for x, y in zip(a, b)) and len(a) == len(b)

# a step is divided without a rest, and the card's standing still goes to what the loader did meanwhile
assert near(live.share(50, 20, 30, 10), (15, 5, 30))
assert near(live.share(50, 0, 30, 10), (0, 0, 50)) and near(live.share(50, 20, 0, 0), (20, 0, 30)) and near(live.share(5, 9, 1, 0), (5, 0, 0)) and near(live.share(-1, -1, 0, 0), (0, 0, 0))
assert [live.slow(p) for p in ((15, 5, 30), (5, 15, 30), (5, 4, 91), (0, 0, 0))] == ["ssd", "copy", None, None]
assert live.slow((15, 5, 30), first=True) == "first" and live.slow((15, 5, 30), more_ram=True) == "ram_gb" and live.slow((1, 20, 30), True, True) == "copy"

# copies that waited for the card count with their bytes only
lane = live.Lane()
assert lane.copying(100) == 0
lane.copied(1000, 2., True); lane.copied(1000, 50., False); lane.copied(0, .1, True)
assert lane.now() == (0., 2000) and abs(lane.copying(2000) - 4.2) < 1e-6

sent, now, still, asked = [], [0.], [0.], [0]
server = types.SimpleNamespace(client_id="page", last_node_id="5:3", send_sync=lambda *message: sent.append(message))
sys.modules["server"] = types.SimpleNamespace(PromptServer=types.SimpleNamespace(instance=server))
ram = [84., 125.]
live.memory = lambda device: asked.__setitem__(0, asked[0] + 1) or ([28.14, 31.8], ram)
loader = types.SimpleNamespace(lane=live.Lane())
c = types.SimpleNamespace(device="cuda", reading=[60, 20, 20], asked=dict(auto_ram=True))
make = lambda **k: live.Live(c, loader, lambda: still[0], 3, lambda: "Clip 2: ", clock=lambda: now[0], **k)
one = make()
now[0] = 1; one.layer(0, 1, 40)
assert not sent and not asked[0]                                     # at most every two seconds
now[0], still[0], loader.lane.ssd = 10, 6, 8
one.layer(0, 20, 40)
(name, said, to), = sent
assert (name, to) == ("magi2_home_live", "page") and json.dumps(said)
assert said == dict(node="5:3", step=1, steps=3, passes=False, clips="Clip 2", part=.5, seconds=[6, 0, 4], slow="first", card_gb=[28.1, 31.8], ram_gb=[84., 125.]), said
now[0] = 20; one.layer(0, 40, 40)
assert len(sent) == 1                                                # its last layer: step() says it
one.step(0); now[0], still[0] = 30, 9; loader.lane.ssd = 12
one.step(1)
assert sent[1][1]["part"] == 1 and sent[1][1]["seconds"] == [6, 0, 14] and sent[2][1]["seconds"] == [3, 0, 7] and sent[2][1]["slow"] == "ssd", sent[1:]      # every step for itself
c.asked["auto_ram"], ram[0] = False, 40.
now[0], still[0], loader.lane.ssd = 40, 14, 20
one.step(2)
assert sent[3][1]["slow"] == "ram_gb"
one.step(4)
assert sent[4][1]["steps"] == 5                                      # a sampler that chooses its own number of steps

# without a page nothing is measured, and a fault costs no clip
some, server.client_id = len(sent), None
none = make(); now[0] = 90; asked[0] = 0; none.layer(0, 5, 40); none.step(0); none.begin()
assert len(sent) == some and not asked[0]
server.client_id, server.send_sync = "page", lambda *message: 1 / 0
bad = make(); bad.step(0); bad.step(1); bad.layer(2, 1, 40); bad.begin()
assert bad.server is None
del sys.modules["server"]
make().step(0)
print("ok")
