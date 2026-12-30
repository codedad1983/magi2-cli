"""'Prompt': every combination of empty fields, speech with quotation marks and line breaks, and the answers of assistants. python tests/test_prompt.py, without ComfyUI and without torch"""
import importlib.util, itertools, json, logging, os
spec = importlib.util.spec_from_file_location("prompt_node", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "prompt_node.py"))
P = importlib.util.module_from_spec(spec); spec.loader.exec_module(P)
said = []
P.logging.getLogger("MAGI-2 Home").addHandler(type("Keep", (logging.Handler,), {"emit": lambda self, r: said.append(r.getMessage())})()); logging.getLogger("MAGI-2 Home").setLevel(logging.INFO)
write = lambda **k: P.MAGI2HomePrompt().write(**{**dict(scene="", what_happens="", camera="", speech="", sounds="", music=P.SOUNDS, style=""), **k})[0]

# every combination of empty fields and every choice of music
FULL = dict(style=("realistic", "Realistic."), scene=("a snowy forest", "A snowy forest."), what_happens=("A moose walks past", "A moose walks past."), speech=("The woman (whispering): Look!", 'The woman says, whispering: "Look!"'),
            camera=("stays still", "The camera stays still."), sounds=("hooves, one snort", "Audio: hooves, one snort."))
for used in itertools.product((0, 1), repeat=len(FULL)):
    given, parts = {}, []
    for on, (name, (typed, wanted)) in zip(used, FULL.items()):
        given[name] = typed if on else " \n "
        parts += [wanted] if on else []
    for music, end in ((P.SOUNDS, []), (P.NONE, ["No music."]), (P.QUIET, ["Quiet music in the background."])):
        assert write(**given, music=music) == " ".join(parts + (end if parts else [])), (given, music)
        text = write(**given, music=music, layout=P.HEADINGS)
        assert bool(text) == bool(parts) and "\n\n\n" not in text and all(line.split(":", 1)[-1].strip() for line in text.split("\n") if ":" in line), text
        assert all((part in text) == bool(on) for on, part in zip(used, ("style:realistic", "context:a snowy forest", "segment_description:A moose walks past", "speaker:The woman\ntext:Look!\ndelivery:whispering", "overall_camera_style:stays still", "ooves, one snort"))), text

# speech
for typed, wanted in {
    "the man: Hello\r\nAnna (in a deep, tired voice): Go home.": 'The man says: "Hello" Anna says, in a deep, tired voice: "Go home."',
    "The woman: It is late\nand cold.\n\nThe man: Yes": 'The woman says: "It is late and cold." The man says: "Yes"',
    'The woman: He said "no" to me': "The woman says: \"He said 'no' to me\"",
    "The woman: He said “no” to me": "The woman says: \"He said 'no' to me\"",
    'She looks up and whispers: "What?"': 'She looks up and whispers: "What?"',
    "Der Mann sagt: „Guten Tag!“": "Der Mann sagt: „Guten Tag!“",
    'He smiles and says "Look: a bird"': 'He smiles and says "Look: a bird"',
    'The man: "Hello': 'The man says: "Hello"',
    "she whispers: come here": 'She whispers: "come here"',
    "The woman, whispering: Come": 'The woman says, whispering: "Come"',
    "ref_1: It's 10:30, let's go!": "ref_1 says: \"It's 10:30, let's go!\"",
    "Meet me at 10:30": 'A voice says: "Meet me at 10:30"',
    "女人：你好": '女人 says: "你好"',
    "Nobody speaks": "Nobody speaks.",
    "The woman:": "",
}.items():
    assert write(speech=typed) == wanted, (typed, write(speech=typed))

# what one typed stays: paragraphs, labels of one's own, marks at the end
assert write(scene="Two shots.", what_happens="Shot 1. She runs.\n\nShot 2. She stops", sounds="wind", music=P.NONE) == "Two shots.\n\nShot 1. She runs.\n\nShot 2. She stops.\n\nAudio: wind.\n\nNo music."
assert write(what_happens="Shot 1. She runs.\nShot 2. She stops.\n\nThe end.", layout=P.HEADINGS).count("segment_description:") == 3
assert write(camera="The camera follows her.", sounds="Sound: rain. No music.", music=P.NONE) == "The camera follows her. Sound: rain. No music."
assert write(camera="handheld, at eye level") == "Camera: handheld, at eye level."
assert write(scene="ref_1 in the kitchen of @Image2") == "ref_1 in the kitchen of @Image2."

# the JSON of Sand.ai's helper
caption = {"global_layer": {"context": "A café", "aesthetics": {"style": "film", "contrast": ""}, "audio_baseline": {"ambience": "rain", "dialogue": {"language": "English", "speaker_tags": ["<subject 1>", "<subject 2>"]}}, "objects_static": [], "video_metadata": {"duration": 10.0}},
           "dynamic_layer": {"timeline_segments": [{"segment_basic_info": {"segment_description": "She waves."}, "text_render": [], "audio": {"dialogue_lines": [{"speaker": "<subject 1>", "text": "Say \"hi\"\nnow"}]}}]}}
wanted = """# global_layer

context:A café

## aesthetics

style:film

## audio_baseline

ambience:rain

### dialogue

language:English

speaker_tags:<subject 1> | <subject 2>

## video_metadata

duration:10.0

# dynamic_layer

## timeline_segments

### timeline_segments1

#### segment_basic_info

segment_description:She waves.

#### audio

##### dialogue_lines

###### dialogue_lines1

speaker:<subject 1>
text:Say "hi"\\nnow
"""
plain = json.dumps(caption, ensure_ascii=False, indent=1)
for answer in (plain, json.dumps(caption), f"Here it is:\n```json\n{plain}\n```\nHave fun!", plain.replace('"She waves."', '"She waves.",'), plain.replace("\\nnow", "\nnow"), json.dumps({"prompt": caption})):
    assert write(from_assistant=answer) == wanted, write(from_assistant=answer)
assert not said

# other answers
for answer, wanted in {"Sure!\n```text\nA fox.  \n\nNo music.\n```\nEnjoy": "A fox.\n\nNo music.", '"A fox runs."': "A fox runs.", '"Hi", she says. "Bye"': '"Hi", she says. "Bye"', "**Prompt:** A fox.": "A fox.", '{"prompt": "A fox."}': "A fox.",
                       '{"global_layer": {"context": "A fox."}}': "# global_layer\n\ncontext:A fox.\n", '{"prompt": {"text": "A fox."}}': "A fox.", "A sign reads {open}.": "A sign reads {open}.", "{}": "{}"}.items():
    assert write(from_assistant=answer) == wanted, (answer, write(from_assistant=answer))
said.clear()
assert write(from_assistant=plain[:200]) == P._text(plain[:200]) and "not complete" in said[0]
assert write(scene="A wood", from_assistant="A fox.") == "A fox." and "other fields" in said[-1]
print("ok")
