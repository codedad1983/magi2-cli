"""Choose Picture, run by ComfyUI's own executor: the nodes behind it wait, then go on with the chosen picture, and what comes before is not made again.
python tests/test_choose.py COMFYUI, without a card"""
import asyncio, logging, os, sys, tempfile
ROOT, COMFY = os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.abspath(sys.argv[1])
sys.path.insert(0, COMFY); os.chdir(COMFY); sys.argv = ["main.py"]
from comfy.cli_args import args
args.cpu = True
import torch
import execution, folder_paths, nodes
assert asyncio.run(nodes.load_custom_node(ROOT)), "the nodes did not load"
logging.getLogger("MAGI-2 Home").setLevel(logging.ERROR)
made, got = [], []


class Make:
    RETURN_TYPES, FUNCTION, OUTPUT_IS_LIST, CATEGORY = ("IMAGE",), "make", (True,), "test"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"seed": ("INT", {"default": 0})}}

    def make(self, seed):
        made.append(seed)
        return ([torch.full((1, 32, 48, 3), .1), torch.full((2, 32, 48, 3), .5), torch.full((1, 64, 32, 3), .9)],)          # four pictures, of two sizes


class Take:
    RETURN_TYPES, FUNCTION, OUTPUT_NODE, CATEGORY = (), "take", True, "test"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"image": ("IMAGE",)}}

    def take(self, image):
        got.append((tuple(image.shape), round(float(image.mean()), 2)))
        return {}


nodes.NODE_CLASS_MAPPINGS.update(TestMake=Make, TestTake=Take)


class Server:
    client_id = last_node_id = last_prompt_id = None

    def __init__(self): self.sent = []
    def send_sync(self, event, data, sid=None): self.sent.append((event, data))
    def send_progress_text(self, *a, **k): pass


with tempfile.TemporaryDirectory() as folder:
    folder_paths.set_temp_directory(folder)
    server = Server()
    run = execution.PromptExecutor(server, cache_type=execution.CacheType.CLASSIC, cache_args={"lru": 0, "ram": 0, "ram_inactive": 0})

    def go(number, seed=1):
        graph = {"1": {"class_type": "TestMake", "inputs": {"seed": seed}}, "2": {"class_type": "MAGI2HomeChoosePicture", "inputs": {"images": ["1", 0], "number": number}}, "3": {"class_type": "TestTake", "inputs": {"image": ["2", 0]}}}
        done = run.execute(graph, f"p{number}{seed}", {}, ["2", "3"]) or run                             # an older ComfyUI keeps the result in the executor
        assert done.success, done.status_messages
        return done.history_result["outputs"]["2"]["magi2_pictures"]

    files = go(0)
    assert not got and made == [1] and len(files) == 4 and all(os.path.exists(os.path.join(folder, f["filename"])) for f in files)
    go(3)
    assert got == [((1, 32, 48, 3), .5)] and made == [1], (got, made)                                     # the pictures are not made again
    go(4)
    assert got[-1] == ((1, 64, 32, 3), .9) and made == [1]
    go(9)
    assert got[-1] == ((1, 64, 32, 3), .9) and made == [1]                                                # more than there are: the last one
    go(1, seed=2)
    assert got[-1] == ((1, 32, 48, 3), .1) and made == [1, 2]
print("the clip waits for a choice and goes on with it")
