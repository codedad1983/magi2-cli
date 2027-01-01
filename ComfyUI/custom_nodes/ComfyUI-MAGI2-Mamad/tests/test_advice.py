"""'What would help?' and the best values for this PC, in 'Time Estimate'. No card. python tests/test_advice.py"""
import os, sys, time, types
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_estimate_node import N, E, graph
import importlib
A = importlib.import_module("magi2_pack.engine.advice")
SMALL = dict(ram_free_gb=28, ssd_gb_s=3.6)                            # a PC with 32 GB of RAM
near = lambda a, b: abs(a - b) <= .15


def ask(pc=SMALL, g=None, clip=None):
    return N.answer(g or graph(), {"pc": pc, "clip": clip or {}}, help=True)


def test_rows():
    a = ask()
    rows = [r for r in a["help"] if not r.get("nothing")]
    groups = {r["group"] for r in rows}
    assert {"ram", "ssd"} <= groups and all(x["per_clip_s"] < 1.03 * y["per_clip_s"] for x, y in zip(rows, rows[1:])), rows
    assert [r["text"] for r in sorted((r for r in rows if r["group"] == "ram"), key=lambda r: r["change"]["pc"]["ram_free_gb"])] == ["64 GB of RAM", "96 GB of RAM", "128 GB of RAM"]
    assert all(near(a["tried"]["per_clip_s"] - r["per_clip_s"], r["gain_s"]) and r["gain_s"] > 0 for r in rows)
    for r in rows:                                                    # a click says the same time
        change = r["change"]
        b = ask({k: v for k, v in {**SMALL, **change.get("pc", {})}.items() if v is not None}, clip=change.get("clip"))
        assert near(b["tried"]["per_clip_s"], r["per_clip_s"]), (r, b["tried"]["per_clip_s"])
    assert "help" not in N.answer(graph()) and "best" not in N.answer(graph())


def test_nothing_to_gain():
    a = ask(dict(card="RTX 3060", card_free_gb=11, ram_free_gb=250, ssd_gb_s=14), graph())
    none = {r["group"]: r for r in a["help"] if r.get("nothing")}
    assert "ssd" in none and "card" not in none, a["help"]             # the card sets the pace, a faster SSD brings nothing
    a = ask(dict(card="RTX PRO 6000", card_free_gb=94, ram_free_gb=120, ssd_gb_s=14))
    assert "card" in {r["group"] for r in a["help"] if r.get("nothing")}, a["help"]


def test_what_makes_it_fit():
    a = ask(dict(card="RTX 3060", ram_free_gb=9, ssd_gb_s=3))
    rows = [r for r in a["help"] if not r.get("nothing")]
    assert not a["tried"]["fits"] and rows and all(r["gain_s"] is None and r["per_clip_s"] > 0 for r in rows), (a["tried"], a["help"])
    assert [r["text"] for r in rows if r["group"] == "ram"][0] == "32 GB of RAM" and all(r["fits"] is False for r in a["help"] if r.get("nothing")), a["help"]


def test_the_ssd_stays_with_another_card():
    a = N.answer(graph())["now"]["pc"]["ssd_gb_s"]
    b = N.answer(graph(), {"pc": {"card": "RTX 4090"}})["tried"]["pc"]["ssd_gb_s"]
    assert a["value"] == b["value"] and a["from"] == b["from"]


def test_best_values():
    g = graph(); g["1"]["inputs"].update(ram_gb=8, trunk_layers=-1, card_gb=-1., piece_tokens=0, keep_free_gb=1.)
    a = N.answer(g, help=True)
    was = {k: dict(n["inputs"]) for k, n in g.items()}
    if a["now"]["per_clip_s"] > 1.02 * N.answer(graph())["now"]["per_clip_s"]:
        (one,) = a["best"]["set"]
        assert (one["node"], one["input"], one["value"], one["old"], one["text"]) == ("1", "ram_gb", 0, 8, "ram_gb 8 → auto"), one
        assert a["best"]["per_clip_s"] < a["best"]["was_s"] == a["now"]["per_clip_s"]
    assert {k: n["inputs"] for k, n in g.items()} == was, "the workflow that came must stay as it is"
    g["1"]["inputs"]["ram_gb"] = 0
    assert N.answer(g, help=True)["best"]["set"] == []
    old, E._this_card = E._this_card, lambda: (None, None, None, None)      # no card here: for the one that was typed
    try:
        g["1"]["inputs"]["ram_gb"] = 6
        assert N.answer(g, help=True)["best"] is None
        b = ask(dict(card="RTX 5090", ram_free_gb=58, ssd_gb_s=2), g)
        assert any(r["text"] == "More RAM, as long as ram_gb sets a limit" for r in b["help"]), b["help"]
        assert [s["input"] for s in b["best"]["set"]] == ["ram_gb"] and near(b["best"]["was_s"], b["tried"]["per_clip_s"]), b["best"]
    finally:
        E._this_card = old


def test_best_counts():
    """With a made-up estimate: what is kept, and what isn't."""
    kind = lambda c, **i: {"class_type": c, "inputs": i}
    g = {"1": kind("MAGI2HomeLoadModel", ram_gb=8, piece_tokens=5000, read_ahead="auto"), "2": kind("MAGI2HomeQuality", model=["1", 0], quality="Fast"),
         "3": kind("MAGI2HomeAttention", model=["2", 0], method="mamad"), "4": kind("MAGI2HomeKSampler", model=["3", 0]), "9": kind("MAGI2HomeLoadModel", ram_gb=5)}
    def run(seconds, **more):
        return A.best(g, ["4"], lambda g: seconds(*(g[k]["inputs"] for k in "123")), N._value, N._above, **more)
    fits = lambda s: {"fits": True, "per_clip_s": s}
    b = run(lambda l, q, a: fits(100 + 50 * (l["ram_gb"] > 0) + 30 * (q["quality"] == "Good") + 20 * (a["method"] == "full")))
    assert [s["text"] for s in b["set"]] == ["ram_gb 8 → auto", "piece_tokens 5000 → auto"] and (b["was_s"], b["per_clip_s"]) == (150, 100)
    b = run(lambda l, q, a: fits(100))                                # no time lost: more detail, but the memory stays as it was
    assert [s["text"] for s in b["set"]] == ["quality Fast → Good", "method mamad → full"]
    b = run(lambda l, q, a: fits(90) if not l["ram_gb"] and q["quality"] == "Fast" and a["method"] != "full" else {"fits": False})
    assert len(b["set"]) == 2 and b["was_s"] is None and b["per_clip_s"] == 90
    b = run(lambda l, q, a: {"fits": False}, clip=lambda g, r: ([{"text": "seconds 30 → 12"}], fits(70)))
    assert [s["text"] for s in b["set"]] == ["seconds 30 → 12"] and b["per_clip_s"] == 70
    assert g["1"]["inputs"]["ram_gb"] == 8


def test_weights():
    a = ask(clip={"weights": "qtip15"})
    assert a["tries"][0].startswith("Weights: QTIP Mix") and a["missing"] == ["weights"] and a["set"] == [], a["tries"]
    assert not any(r.get("change", {}).get("clip", {}).get("weights") == "qtip15" for r in a["help"])
    old = N._installed
    try:
        N._installed = lambda key: "sub/x.safetensors"
        assert ask(clip={"weights": "qtip15"})["set"] == [{"node": "1", "input": "experts", "value": "sub/x.safetensors"}, {"node": "1", "input": "trunk", "value": "auto"}]
    finally:
        N._installed = old
    assert ask(clip={"weights": "other"})["tried"]["wrong"]
    F = importlib.import_module("magi2_pack.engine.download").FILES
    assert all(file in F and (key == "ours" or key in E.ONE) for key, (file, _) in A.WEIGHTS.items()) and all(E._known(c) == c for c in A.CARDS)


def test_quick_enough():
    t = time.time(); N.answer(graph()); one = time.time() - t
    t = time.time(); N.answer(graph(), help=True); all_ = time.time() - t
    print(f"      one estimate {one:.3f} s, with all rows {all_:.3f} s")
    assert all_ < 5


if __name__ == "__main__":
    bad = 0
    for name, test in list(globals().items()):
        if name.startswith("test_") and callable(test):
            try:
                test(); print("ok  ", name)
            except Exception:
                import traceback
                bad += 1; print("FAIL", name); traceback.print_exc()
    sys.exit(bad)
