"""'Idea': what the writer is asked, which one is chosen, what becomes of its answer, when a prompt is written anew, and Ollama and LM Studio. python tests/test_idea.py, without ComfyUI and without weights"""
import importlib, json, os, sys, threading, types
from http.server import BaseHTTPRequestHandler, HTTPServer
import torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pack = types.ModuleType("magi2_pack"); pack.__path__ = [ROOT]; sys.modules["magi2_pack"] = pack
sys.modules["folder_paths"] = types.SimpleNamespace(get_filename_list=lambda kind: ["t5.safetensors", "sub/qwen3.5_9b_w4a8_gptq.safetensors"])
stopped = []
mm = types.SimpleNamespace(throw_exception_if_processing_interrupted=lambda: stopped and (_ for _ in ()).throw(KeyboardInterrupt()))
sys.modules["comfy"] = types.ModuleType("comfy"); sys.modules["comfy.model_management"] = sys.modules["comfy"].model_management = mm
N, I = importlib.import_module("magi2_pack.idea_node"), importlib.import_module("magi2_pack.engine.idea")
assert (N.FIRST, N.REFERENCE, N.LOOK) == (I.FIRST, I.REFERENCE, I.LOOK) == tuple(I.PICTURE)


def fails(what, words):
    try: what()
    except I.IdeaError as e: assert words in str(e), e
    else: raise AssertionError(f"no error: {words}")


# what is asked
text = I.request(" a {cat} steals a sausage \n", 5.)
assert text.endswith("The clip is 5 seconds long.\n\nMY IDEA:\na {cat} steals a sausage") and text.count("MY IDEA:") == 1 and "No music." in text and "picture of the clip. Name" not in text
assert I.PICTURE[I.FIRST] in I.request("x", 5, 1) and "called ref_1, ref_2, in this order" in I.request("x", 5, 2, I.REFERENCE) and "called ref_1." in I.request("x", 5, 1, I.REFERENCE)

# who writes
OURS = "qwen3.5_27b_w4a8_int.safetensors"
sizes = {OURS: 18.3e9, "qwen3.5_9b_w4a8_gptq.safetensors": 7.3e9, "gemma4_e2b_it_int8_convrot.safetensors": 5.2e9}
for card, there, wanted in ((25.3e9, sizes, OURS), (33e9, [OURS], OURS), (12.8e9, sizes, "qwen3.5_9b_w4a8_gptq.safetensors"), (8.5e9, sizes, "gemma4_e2b_it_int8_convrot.safetensors"), (6e9, sizes, "gemma4_e2b_it_int8_convrot.safetensors"),
                            (12.8e9, [OURS], OURS), (25e9, [], None), (25.3e9, list(sizes)[1:], "qwen3.5_9b_w4a8_gptq.safetensors")):
    assert I.choose(list(there), sizes, card, OURS) == wanted, (card, there)
assert [bool(I.WRITERS.search(n)) for n in (OURS, "qwen3.8_27b_w4a8.safetensors", "gemma4_12b_bf16.safetensors", "umt5_xxl_fp16.safetensors", "qwen_2.5_vl_7b.safetensors", "clip_l.safetensors")] == [True, True, True, False, False, False]

# its answer
for answer, wanted in {"```text\nA cat.\n\nNo music.\n```": "A cat.\n\nNo music.", "<think>\nHm, ```a```\n</think>\n\nA cat.": "A cat.", "Hm.</think>A cat.": "A cat.", "A cat.": "A cat."}.items():
    assert I.finished(answer) == wanted, I.finished(answer)
fails(lambda: I.finished("<think>x</think>\n"), "another seed")

# when it writes anew
asked = []
node = N.MAGI2HomeIdea()
node._ask = lambda I_, text, pictures, *rest: asked.append((text, len(pictures))) or f"Prompt {len(asked)}"
write = lambda idea="a cat", seconds=5., seed=0, **more: node.write(idea, seconds, seed, **more)
one = write()
assert one["result"] == ("Prompt 1",) == write()["result"] and len(asked) == 1 and one["ui"]["idea_prompt"] == ["Prompt 1"]
assert write(prompt=" My own \n") == {"ui": {}, "result": ("My own",)} and len(asked) == 1
picture = torch.rand(2, 1500, 900, 4)
others = [dict(idea="a dog"), dict(seconds=6.), dict(seed=1), dict(temperature=.5), dict(picture=picture), dict(picture=picture, picture_is=N.LOOK), dict(picture=picture * .5)]
assert len({write(**o)["result"] for o in others for _ in "12"}) == len(others) == len(asked) - 1 and asked[-1][1] == 2
assert I.smaller(picture[:1]).shape == (1, 1024, 614, 3) and I.smaller(picture[:1, :80, :90]).shape == (1, 80, 90, 3)
key = one["ui"]["idea_key"][0]
note = {"id": 7, "type": "MAGI2HomeIdea", "properties": {"magi2_idea": {"text": "From the MP4", "key": key}}}
for flow in ({"nodes": [{"id": 1}, note]}, {"nodes": [], "definitions": {"subgraphs": [{"nodes": [note]}]}}):       # another PC, or ComfyUI was started again
    I.kept.clear()
    assert write(extra_pnginfo={"workflow": flow})["result"] == ("From the MP4",)
I.kept.clear(); before = len(asked)
assert write(seed=9, extra_pnginfo={"workflow": flow})["result"] != ("From the MP4",) and len(asked) == before + 1
assert write(extra_pnginfo=None)["result"] == (f"Prompt {before + 2}",)
fails(lambda: write(idea=" "), "Write your idea")
assert N.MAGI2HomeIdea.VALIDATE_INPUTS("auto") is True and "not found" in N.MAGI2HomeIdea.VALIDATE_INPUTS("gone.safetensors")

# Ollama and LM Studio
heard, slow = [], threading.Event()


class Program(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def answer(self, what, code=200):
        body = json.dumps(what).encode()
        self.send_response(code); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

    def do_GET(self): self.answer({"data": [{"id": "nomic-embed-text"}, {"id": "qwen3.5:9b"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        heard.append((self.path, body))
        if self.path == "/v1/chat/completions":
            if body["model"] == "slow": slow.wait(20)
            return self.answer({"error": "no such model"}, 404) if body["model"] == "gone" else self.answer({"choices": [{"message": {"content": "<think>x</think>\n```\nA cat.\n```"}}]})
        self.answer({}, 404 if kind == "LM Studio" and self.path == "/api/generate" else 200)


server = HTTPServer(("127.0.0.1", 0), Program); server.daemon_threads = True
from socketserver import ThreadingMixIn
server.__class__ = type("Many", (ThreadingMixIn, HTTPServer), {"daemon_threads": True})
threading.Thread(target=server.serve_forever, daemon=True).start()
here = f"127.0.0.1:{server.server_port}"
for kind, last in (("Ollama", ("/api/generate", {"model": "qwen3.5:9b", "keep_alive": 0})), ("LM Studio", ("/api/v1/models/unload", {"instance_id": "qwen3.5:9b"}))):
    heard.clear()
    got = N.MAGI2HomeIdea().write("a cat", 5., 2 ** 40 + 3, picture=picture[:1], writer=N.PROGRAM, address=f"http://{here}/v1/", temperature=.3 if kind == "Ollama" else .4)
    assert got["result"] == ("A cat.",) and heard[-1] == last, heard
    path, body = heard[0]
    assert path == "/v1/chat/completions" and body["model"] == "qwen3.5:9b" and body["seed"] == 3 and body["messages"][0]["content"][1]["image_url"]["url"].startswith("data:image/jpeg;base64,/9j/")
kind = "Ollama"
I.PORTS = ("http://127.0.0.1:9", f"http://{here}")
assert I.ask("", "", "x", [], 0, 0., 100) and heard[-2][1]["messages"][0]["content"] == "x"
fails(lambda: I.ask(here, "gone", "x", [], 0, 0., 100), "error 404")
fails(lambda: I.ask("127.0.0.1:9", "", "x", [], 0, 0., 100), "Nothing answers")
for far in ("http://8.8.8.8", "ftp://127.0.0.1", "169.254.169.254.nip.invalid"):
    fails(lambda: I.home(far), "")
fails(lambda: I.home("8.8.8.8"), "not in your own network")
stopped.append(1)
try: N.MAGI2HomeIdea().write("a slow cat", 5., 0, writer=N.PROGRAM, address=here, model_name="slow")
except KeyboardInterrupt: pass
else: raise AssertionError("× did not stop it")
slow.set()
print("ok")
