"""What the page hears about the seconds of each step. python tests/test_time_left.py"""
import importlib.util, json, sys, types
from pathlib import Path

spec = importlib.util.spec_from_file_location("time_left", Path(__file__).parents[1] / "engine" / "time_left.py")
time_left = importlib.util.module_from_spec(spec)
spec.loader.exec_module(time_left)
sent = []
server = types.SimpleNamespace(client_id="page", last_node_id="5:3", send_sync=lambda *message: sent.append(message))
sys.modules["server"] = types.SimpleNamespace(PromptServer=types.SimpleNamespace(instance=server))
time_left.tell([7.123, 5], 2)
assert sent == [("magi2_home_steps", {"node": "5:3", "seconds": [7.12, 5.0], "rounds": 2}, "page")] and json.dumps(sent), sent
server.client_id = None                                              # started by a program, not by a page
time_left.tell([1])
server.client_id, server.send_sync = "page", lambda *message: 1 / 0
time_left.tell([1])                                                  # a fault stays without effect
del sys.modules["server"]
time_left.tell([1])
assert len(sent) == 1
print("ok")
