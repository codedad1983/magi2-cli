"""Prompts from anywhere: @Image1 and the like, and the JSON of Sand.ai's prompt helper, in the prompt itself. python tests/test_labels.py"""
import importlib.util, json, logging, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(path):
    spec = importlib.util.spec_from_file_location(os.path.basename(path)[:-3], os.path.join(ROOT, path))
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


L, P = load("engine/labels.py"), load("prompt_node.py")
said = []
logging.getLogger("MAGI-2 Home").addHandler(type("Said", (logging.Handler,), {"emit": lambda self, record: said.append(record.getMessage())})())

# ---- names
for typed, wanted in {
    "@Image1 and @Figure2, @Video1 @Audio1 @Ref3": "figure_1 and figure_2, video_1 audio_1 ref_3", "@image_1's hat, @IMAGE12.": "figure_1's hat, figure_12.", "@ref_3 @Ref 4": "ref_3 ref_4",
    "@img1 @pic2 @Image 3 @reference-4 @sound2": "figure_1 figure_2 figure_3 ref_4 audio_2", "<image_1> <<<video_2>>> <ref 3> [Image 1] [audio2]": "figure_1 video_2 ref_3 figure_1 audio_2",
    "a man[Image 1]walks": "a man figure_1 walks", "让@图片1走向@视频2，声音是@音频1。": "让figure_1走向video_2，声音是audio_1。", "让@Image1走": "让figure_1走", "She waves.@Image1 smiles": "She waves.figure_1 smiles",
}.items():
    assert L.names(typed) == wanted, (typed, L.names(typed))
    assert L.names(wanted) == wanted                                 # once is enough
for same in ("test@Image1.example", "me.too@video1.example", "a-b+c@ref1.example", "josé@image1.example", "@@Image1", "@Image", "@Image1a", "@Image1_x", "@imagery1", "@anna1", "<subject 1>", "[1]", "Image 1 of 3", "figure_1", "[00:01]", "{a|b}", ""):
    assert L.names(same) == same, (same, L.names(same))
long = " ".join(f"@Image{i}" for i in range(1, 51)) + " " + " ".join(f"@Video{i} @Audio{i}" for i in range(1, 11))
kinds = ["image"] * 50 + ["video", "audio"] * 10
assert L.names(long).split() == [f"figure_{i}" for i in range(1, 51)] + [x for i in range(1, 11) for x in (f"video_{i}", f"audio_{i}")] and not L.lost(long + " @Ref70 ref_1", kinds)

# ---- names without a reference, as they were typed and once each
assert L.lost("@Image3 @Image2 @Image3 figure_4 @Video1 ref_3 ref_4 @Ref5 @Audio1 a@Image9.example", ["image", "image", "audio"]) == ["@Image3", "figure_4", "@Video1", "ref_4", "@Ref5"]
assert L.lost("ref_1 ref_2 ref_3 @Ref12 @Image2", ["image", "video", "image"], (1, 3, 12)) == ["ref_2"]
assert L.lost("@Image0 @Ref0", ["image"]) == ["@Image0", "@Ref0"] and L.lost("@Image1 of ref_2") == ["@Image1", "ref_2"] and not L.lost("A fox at 2:30, figure 1.")

# ---- the helper's JSON, for a clip from words and one from a picture. The headings are those of render_markdown, as Sand.ai's enhancer calls it
words = {"global_layer": {"context": "A café", "aesthetics": {"style": "film", "contrast": ""}}, "dynamic_layer": {"timeline_segments": [{"segment_basic_info": {"segment_description": "@Image1 waves."}}]}}
picture = {"global_caption": {"core_caption": "A fox.", "visual_design": "soft\nlight", "continuity_requirements": ["same fox", "same snow"]}, "reference_bank": [{"id": "ref_1", "keep": ["face"]}],
           "shot_timeline": [{"shot": 1, "time": [0.0, 2.5], "description": "It runs."}, {"shot": 2, "beats": [["a", "b"], ["c"]]}], "audio_event_timeline": [{"t": 1, "sound": "wind"}], "visible_text": [], "generation_requirements": ["no cuts"]}
wanted = """# global_caption

core_caption:A fox.
visual_design:soft\\nlight

continuity_requirements:same fox | same snow

# reference_bank

## reference_bank1

id:ref_1

keep:face

# shot_timeline

## shot_timeline1

shot:1

time:0.0 | 2.5
description:It runs.

## shot_timeline2

shot:2

### beats

#### beats1

item1:a
item2:b
#### beats2

item1:c

# audio_event_timeline

## audio_event_timeline1

t:1
sound:wind

generation_requirements:no cuts
"""
assert P.markdown(picture) == wanted
for one in (words, picture, {"shot_timeline": [{"description": "x"}], "audio_event_timeline": [{"sound": "y"}]}, {"global_caption": {"core_caption": "A fox."}}, {"dynamic_layer": {"timeline_segments": [{"a": "b"}]}}):
    made, plain, wide = P.markdown(one), json.dumps(one, ensure_ascii=False), json.dumps(one, ensure_ascii=False, indent=2)
    for typed in (plain, wide, f"\n {wide}\n", json.dumps({"prompt": one}), json.dumps([one]), f"Here it is:\n```json\n{wide}\n```\nHave fun!", wide[:-2] + ",\n}", *([wide.replace('"', "”")] if "\\" not in wide else [])):
        assert P.rendered(typed) == made, (typed, P.rendered(typed))
    assert P.rendered(f"ref_1: the woman.\n\n{wide}\nNo music.") == f"ref_1: the woman.\n\n{made.strip()}\n\nNo music."
    assert P.rendered(made) == made
    assert "context" in P.MAGI2HomePrompt().write(plain.replace("{", "").replace("}", ""), "", "", "", "", "none", "")[0] or one is not words; assert "from_assistant" in said.pop() and not said
assert P.rendered(json.dumps([words, picture])) == P.markdown(words) + "\n" + P.markdown(picture)
assert P.rendered('{"global_caption": "A fox."}') == "A fox."
assert "figure_1 waves." in L.names(P.rendered(json.dumps(words))) and not said
for same in ("", "A fox.", "{a|b} fox", '{"scene": "A fox."}', '{"prompt": "A fox."}', "A sign reads {open}.", 'She says: "global_layer".', "# global_layer\n\ncontext:x\n", "[1, 2]"):
    assert P.rendered(same) == same and not said, same
broken = json.dumps(words)[:80]
assert P.rendered(broken) == broken and "not complete" in said.pop() and not said
print("names of references and the prompt helper's JSON: right in every form")
