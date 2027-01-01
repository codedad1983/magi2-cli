"""Run with python3 tests/test_night_list.py. Without ComfyUI, torch and a card."""
import importlib.util
import json
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("night_list", ROOT / "engine/night_list.py")
N = importlib.util.module_from_spec(spec)
spec.loader.exec_module(N)


def wrong(f, *given):
    try:
        f(*given)
    except N.Wrong as e:
        return str(e)
    raise AssertionError("nothing wrong found")


words = lambda text: [r.get("words") for r in N.read(text)[0]]

# one prompt per line, also as people number and mark them
assert words("A cat, asleep.\n\n A dog; wet. \r\nA fox") == ["A cat, asleep.", "A dog; wet.", "A fox"] and N.read(" ") == ([], [])
assert words("1. A cat\n2. A dog") == ["A cat", "A dog"] and words("- A cat\n* A dog") == ["A cat", "A dog"] and words('"A cat"\n“A dog”') == ["A cat", "A dog"]
assert words("2 cats run\n3 dogs run") == ["2 cats run", "3 dogs run"] and words("12. a\n4. b") == ["12. a", "4. b"]
assert words("Shot 1.\nShot 2.\n---\nA dog\n\n----\n") == ["Shot 1.\nShot 2.", "A dog"] and words("prompt\nA cat\nA dog") == ["A cat", "A dog"]
assert words("A cat, says: \"Hello, you\"\nA dog, wet, cold") == ['A cat, says: "Hello, you"', "A dog, wet, cold"]

# tables
table = [{"words": "A cat, asleep", "seed": "7", "seconds": "5", "size": "1280x720"}, {"words": "A dog", "seconds": "2.5"}]
assert N.read("Prompt\tSeed\tLength\tSize\nA cat, asleep\t7\t5\t1280x720\nA dog\t\t2.5\t")[0] == table
assert N.read('prompt,seed,seconds,resolution\n"A cat, asleep",7,5,1280x720\nA dog,,2.5,')[0] == table
assert N.read("prompt;seed;duration;size\nA cat, asleep;7;5;1280x720\nA dog;;2.5;")[0] == table
assert N.read("Here is it:\n".replace("Here is it:\n", "") + "| Prompt | Seed | Seconds | Size |\n|---|:-:|---|---|\n| A cat, asleep | 7 | 5 | 1280x720 |\n| A dog | | 2.5 | |")[0] == table
assert N.read(json.dumps([{"prompt": "A cat, asleep", "seed": 7, "seconds": 5, "size": "1280x720"}, {"prompt": "A dog", "seconds": 2.5, "seed": None}]))[0] == table
assert words('{"prompts": ["A cat", "A dog"]}') == ["A cat", "A dog"] and words("[A cat] sits\nA dog") == ["[A cat] sits", "A dog"]
assert N.read('words\tname\n"Shot 1.\nShot 2."\tfox\nA dog\tdog')[0] == [{"words": "Shot 1.\nShot 2.", "name": "fox"}, {"words": "A dog", "name": "dog"}]      # a cell with two lines, as spreadsheets copy it
rows, notes = N.read("fox\tA fox runs through the snow\t640x368\tfox.png\t7\ncat\tA cat sleeps on a warm stove\t896x512\tcat.png\t8")
assert rows[0] == {"name": "fox", "words": "A fox runs through the snow", "size": "640x368", "picture": "fox.png"} and "Column 5" in notes[0], (rows, notes)
assert N.column("Picture 2") == "picture 2" and N.column("First picture") == "picture" and N.column("Image1") == "picture" and N.column("Load LoRA.strength_model") == "Load LoRA.strength_model"
assert N.read("steps\tcfg\n8\t1\n16\t2", lambda head: head in ("steps", "cfg"))[0] == [{"steps": "8", "cfg": "1"}, {"steps": "16", "cfg": "2"}]
assert "1001" in wrong(N.read, "a\n" * 1001)

# every example workflow can be used, or says why not
flows = {f.stem[11:-4]: N.clean(json.loads(f.read_text("utf-8"))) for f in sorted((ROOT / "workflows/api").glob("*.json"))}
for name in ("main", "t2v", "first_frame", "small_steps", "references", "lora_8_steps", "quality", "idea", "continue_lora_8_steps", "ksampler", "variations"):
    can = N.places(flows[name])
    assert len(can["words"]) == 1 and can["seed"], (name, can)
flow = flows["first_frame"]
files = lambda column: ["cat.png", "pets/Fox.PNG"]
rows, _ = N.read("words\tseed\tseconds\tsize\tpicture\tname\nA cat\t123456789012345678\t0:08\t720p\tC:\\pics\\cat.png\t\nA fox\t\t\t512 × 896\tfox\tFox: 1/2\n\t\t7,5\t\t\t\nA wolf\tx\t\t\tcat\t\nA wolf\t\t\t\twolf.png\t")
changes, notes = N.plan(flow, rows, files)
value = lambda graph, column: graph[N.places(graph)[column][0][0]]["inputs"][N.places(graph)[column][0][1]]
one, two, three = (N.filled(flow, c["set"], "Night list/" + N.label(r, i, 3)) for i, (c, r) in enumerate(zip(changes[:3], rows), 1))
assert [value(one, k) for k in ("words", "seed", "seconds", "width", "height", "picture")] == ["A cat", 123456789012345678, 8, 1280, 720, "cat.png"]
assert [value(two, k) for k in ("words", "width", "height", "picture")] == ["A fox", 512, 896, "pets/Fox.PNG"] and value(two, "seed") == value(flow, "seed")
assert value(three, "words") == value(flow, "words") and value(three, "seconds") == 7.5
assert "whole number" in changes[3]["wrong"] and "input folder" in changes[4]["wrong"] and flow == N.clean(json.loads((ROOT / "workflows/api/magi2_home_first_frame_api.json").read_text("utf-8")))
save = N.saves(flow)[0]
assert one[save]["inputs"]["filename_prefix"] == "Night list/001 A cat" and two[save]["inputs"]["filename_prefix"] == "Night list/002 Fox 1 2"

# the same words twice are two clips, several samplers keep their distance
changes, _ = N.plan(flow, [{"words": "A"}, {"words": "A"}, {"words": "B"}, {"words": "A", "name": "x"}])
assert [value(N.filled(flow, c["set"], ""), "seed") - value(flow, "seed") for c in changes] == [0, 1, 0, 2]
two = {**flows["t2v"], "20": {"class_type": "MAGI2HomeKSampler", "inputs": {**flows["t2v"]["5"]["inputs"], "seed": 50, "latent_image": ["5", 0]}}}
two = {k: {**n, "inputs": {**n["inputs"], **({"samples": ["20", 0]} if n["class_type"] == "MAGI2HomeDecode" else {})}} for k, n in two.items()}
new = N.filled(two, N.plan(two, [{"words": "A", "seed": "100"}])[0][0]["set"], "")
assert (new["5"]["inputs"]["seed"], new["20"]["inputs"]["seed"]) == (100, 108)

# any other setting, by its name
changes, notes = N.plan(flows["t2v"], [{"words": "A", "steps": "8", "mood": "sad", "MAGI-2 Home Empty Latent.fps": "25", "drop last frames": "no", "quality": "bal"}], None, lambda kind, name, text: "balanced" if name == "quality" else None)
new = N.filled(flows["t2v"], changes[0]["set"], "")
assert new["5"]["inputs"]["steps"] == 8 and new["3"]["inputs"]["fps"] == 25 and new["7"]["inputs"]["drop_last_frames"] is False and new["5"]["inputs"]["quality"] == "balanced" and "mood" in notes[0]
assert "Load Image" in wrong(N.plan, flows["t2v"], [{"words": "A", "picture": "x.png"}]) and "2 prompts" in wrong(N.plan, flows["generations"], [{"words": "A"}])
assert "Several Prompts" in wrong(N.plan, flows["several_prompts"], [{"words": "A"}]) and "saves" in wrong(N.plan, flows["scenes"], [{"words": "A"}])
idea = N.plan(flows["idea"], [{"idea": "A fox at night"}, {"words": "A finished prompt", "seconds": "9"}])[0]
new = [N.filled(flows["idea"], c["set"], "")["12"]["inputs"] for c in idea]
assert (new[0]["idea"], new[0]["prompt"]) == ("A fox at night", "") and new[1]["prompt"] == "A finished prompt" and new[1]["seconds"] == 9

# names of files and folders, and the workflow in the MP4
assert N.folder("../../etc") == "etc" and N.folder(" .. ") == "Night list" and N.folder("a\\b:c") == "a b c" and N.label({"name": "../x"}, 1, 5) == "001 x" and "%" not in N.label({"words": "50%year%"}, 1, 5)
assert N.label({"words": "A very long prompt that goes on and on, with many words"}, 12, 2000) == "0012 A very long prompt that goes on and on" and len(N.label({"words": "狐" * 300}, 1, 1).encode()) <= 124
ui = {"nodes": [{"id": 2, "type": "MAGI2HomeTextEncode", "widgets_values": ["qwen", "old"]}, {"id": 9, "type": N.KIND, "widgets_values": ["all my prompts"]}]}
assert N.page(ui, {"2|prompt": [2, 1]}, [["2", "prompt", "new"]])["nodes"] == [{"id": 2, "type": "MAGI2HomeTextEncode", "widgets_values": ["qwen", "new"]}] and ui["nodes"][0]["widgets_values"][1] == "old"
assert N.page(ui, {}, [["2", "prompt", "new"]]) is None and N.page(None, {}, []) is None
assert N.KIND not in json.dumps(N.clean({"9": {"class_type": N.KIND, "inputs": {}}, **flow}))

# the list itself: done, failed, cancelled, a crash
with tempfile.TemporaryDirectory() as folder:
    path = Path(folder) / "user/list.json"
    night = N.Night(path.as_posix())
    assert night.show() == {"rows": []} and night.next() == []
    rows = N.read("A\nB\nC\nD")[0]
    night.start("My/night", flow, None, None, rows, N.plan(flow, rows)[0], [100, 100, 200, 100], "s")
    assert night.left() == 500 and night.prompt(night.next())[0][save]["inputs"]["filename_prefix"] == "My night/001 A"
    night.begin(night.next(), "k1"); night.finish(night.running(), [{"filename": "a.mp4"}], took=150)
    assert night.left() == 600 and night.show()["count"]["done"] == 1                       # slower than estimated
    night.begin(night.next(), "k2"); night.finish(night.running(), [], "out of memory")
    assert night.next()[0]["name"] == "003 C"
    night.begin(night.next(), "k3")
    night = N.Night(path.as_posix()); night.restarted(lambda row: [])                       # ComfyUI crashed during C
    assert night.running() == [] and night.next()[0]["name"] == "003 C" and night.next()[0]["tries"] == 1
    night.begin(night.next(), "k4")
    night = N.Night(path.as_posix()); night.restarted(lambda row: [])
    assert night.rows[2]["state"] == N.FAILED and "2 times" in night.rows[2]["error"] and night.next()[0]["name"] == "004 D"      # not a third time: the rest would never come
    night.begin(night.next(), "k5")
    again = N.Night(path.as_posix()); again.restarted(lambda row: [{"filename": "d.mp4"}])  # it had been saved
    assert again.rows[3]["state"] == N.DONE and not again.open()
    night.wait("cancelled", night.running())
    assert night.next() == [] and night.show()["why"] == "cancelled" and night.rows[3]["tries"] == 0
    night.do("go"); assert night.next()[0]["name"] == "004 D"
    night.start("second", flow, None, None, rows[:1], N.plan(flow, rows[:1])[0], [None])    # more while one runs
    assert len(night.rows) == 5 and night.prompt([night.rows[4]])[0][save]["inputs"]["filename_prefix"] == "second/001 A"
    night.do("leave", 3); assert night.next()[0]["name"] == "001 A" and night.rows[3]["state"] == N.LEFT
    night.do("again"); assert [r["state"] for r in night.rows] == [N.DONE, N.WAITING, N.WAITING, N.LEFT, N.WAITING]
    night.do("pause"); assert night.next() == []
    night.do("leave"); night.do("clear"); assert night.show() == {"rows": []}
    # rows that differ only in the prompt share a Run
    flow = flows["t2v"]
    rows = N.read("prompt\tseconds\nA\t5\nB\t5\nC\t8\nD\t5\nE\t5\nF\t5")[0]
    night.start("x", flow, None, None, rows, N.plan(flow, rows)[0], [100] * 6, "s", 4)
    some = night.next()
    assert [r["name"] for r in some] == ["001 A", "002 B", "004 D", "005 E"]
    graph, ui = night.prompt(some)
    encoder = graph["2"]["inputs"]
    assert ui is None and graph["2"]["class_type"] == "MAGI2HomeTextEncodeSeveral" and encoder["prompts"] == "4" and encoder["prompts.prompt_3"] == "D" and "prompt" not in encoder and value(graph, "seconds") == 5
    assert graph[graph["9"]["inputs"]["filename_prefix"][0]] == {"class_type": N.NAMES_KIND, "inputs": {"names": "x/001 A\nx/002 B\nx/004 D\nx/005 E", "clips": ["8", 0]}}
    assert N.names_for(["x/001 A", "x/002 B", "x/004 D"], 3) == ["x/001 A", "x/002 B", "x/004 D"] and N.names_for(["x/001 A", "x/002 B", "x/004 D"], 2) == ["x/001-004 clip 1", "x/001-004 clip 2"]
    assert N.names_for(["x 001 A b", "x 002 B b"], 1) == ["x 001-002 clip 1"]
    night.begin(some, "k"); night.finish(some, [{"filename": f"{n}_00001_.mp4"} for n in ("002 B", "001 A", "005 E")], took=300)       # D is missing: made again, alone
    assert [r["state"] for r in night.rows] == [N.DONE, N.DONE, N.WAITING, N.WAITING, N.DONE, N.WAITING] and night.rows[1]["files"][0]["filename"].startswith("002") and night.rows[0]["took"] == 75
    assert [r["name"] for r in night.next()] == ["003 C"]
    night.begin(night.next(), "k"); night.finish(night.running(), [{"filename": "y"}])
    assert [r["name"] for r in night.next()] == ["004 D"]
    two = [[["2", "prompt", "A"]], [["2", "prompt", "B"]]]
    assert N.shared(flow, two, ["a", "b"], "x") and N.shared(flows["variations"], two, ["a", "b"], "x") is None and N.shared(flows["idea"], [[], []], ["a", "b"], "x") is None and N.shared(flows["several_seeds"], two, ["a", "b"], "x") is None
    night.do("leave"); night.do("clear")
    night.start("x", flow, None, None, rows, N.plan(flow, rows)[0], [100] * 6, "s", 2)
    night.begin(night.next(), "k"); night.finish(night.running(), [{"filename": "001-002 clip 1_00001_.mp4"}])                              # somebody stopped one of them
    assert [r["state"] for r in night.rows[:2]] == [N.DONE] * 2 and night.rows[1]["files"]
    night.do("leave"); night.do("clear")
    night.start("x", flow, None, None, rows, N.plan(flow, rows)[0], [100] * 6, "s", 4)
    night.begin(night.next(), "k"); night = N.Night(path.as_posix()); night.restarted(lambda rows: [{"filename": "001 A_00001_.mp4"}])      # a crash in a shared Run
    assert [r["state"] for r in night.rows] == [N.DONE] + [N.WAITING] * 5 and [r["name"] for r in night.next()] == ["002 B"] and night.rows[1]["alone"]
    path.write_text("{broken"); assert N.Night(path.as_posix()).rows == []
print("all right")
