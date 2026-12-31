"""The RAM for the next clip goes back when ComfyUI's button 'Unload Models' or 'Free model and node cache' is pressed, and after every run with keep_ram off. Not in between.
python tests/test_give_back.py COMFYUI, without a card and without weights. The RAM of this program and of the PC is measured with 1 GB"""
import asyncio, importlib, os, sys, weakref
ROOT, COMFY = os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.abspath(sys.argv[1])
sys.path.insert(0, COMFY); os.chdir(COMFY); sys.argv = ["main.py"]
from comfy.cli_args import args
args.cpu = True
import psutil
import torch
import execution
import nodes
plain = execution.PromptQueue.get_flags
assert asyncio.run(nodes.load_custom_node(ROOT)), "the nodes did not load"
O = sys.modules[nodes.NODE_CLASS_MAPPINGS["MAGI2HomeEmptyLatent"].__module__]
N, S, L, B, G, T = (importlib.import_module(O.__package__.removesuffix(".engine") + "." + name) for name in ("nodes", "engine.session", "engine.loader", "engine.give_back", "engine.generations", "engine.together"))
rss = lambda: psutil.Process().memory_info().rss / 1e9


class Loader:
    """As much of the real one as holds the RAM."""
    def __init__(self):
        self.memory = L.Memory(int(1e9), "cpu")
        self.memory.data.fill_(1)
        self.host_bytes = self.memory.size

    def close(self):
        self.memory.close()


def hold(session):
    if session.loader is None:
        session.loader = Loader()
    S._holder = weakref.ref(session)


class Server:
    last_node_id = None

    def queue_updated(self): pass


queue = execution.PromptQueue(Server())
queue.on_change = lambda: None
session, empty = S.Session(), rss()
hold(session)
full, left = rss(), psutil.virtual_memory().available / 1e9
assert full - empty > .9
assert queue.get_flags() == {} and session.loader                    # ComfyUI asks all the time
nodes_mm = importlib.import_module("comfy.model_management")
nodes_mm.unload_all_models()
assert session.loader                                                # other nodes and we ourselves call this before a clip: that is no button
for flags in ({"unload_models": True}, {"free_memory": True}, {"unload_models": True, "free_memory": True}, {"unload_models": False, "free_memory": True}):
    hold(session)
    queue.currently_running[0] = "a clip"
    for name, value in flags.items():
        queue.set_flag(name, value)
    assert queue.get_flags(reset=False) == flags and session.loader  # not while something runs
    queue.currently_running.clear()
    assert queue.get_flags() == flags and session.loader is None and queue.get_flags() == {}
    assert rss() - empty < .1, (empty, rss())
print(f"RAM of this program: {empty:.1f} GB, with the share {full:.1f} GB, after the button {rss():.1f} GB. Free on the PC: {left:.1f} GB before, {psutil.virtual_memory().available / 1e9:.1f} GB after")
queue.set_flag("unload_models", False)
hold(session)
queue.get_flags()
assert session.loader


# another workflow whose models don't fit beside our RAM gets it by itself, before it runs
import tempfile
import folder_paths
from pathlib import Path
place, real = Path(tempfile.mkdtemp()), importlib.import_module(O.__package__ + ".settings")
folder_paths.add_model_folder_path("diffusion_models", str(place))
for name in ("a.safetensors", "b.gguf"):
    with open(place / name, "wb") as f: f.truncate(int(20e9))        # takes no space
one, two = ({key: {"class_type": "UNETLoader", "inputs": {"unet_name": name, "weight_dtype": "default", "steps": 3}}, "2": {"class_type": "KSampler", "inputs": {"model": [key, 0]}}} for key, name in (("1", "a.safetensors"), ("3", "b.gguf")))
free, was = [30.], real.free_ram_gb
real.free_ram_gb = lambda: free[0]


def run(graph):
    """What ComfyUI's worker does. True: our RAM is still there."""
    queue.put((0, "id", graph, {}, [], {}))
    item, number = queue.get()
    assert item[2] is graph
    queue.currently_running.clear()
    return session.loader is not None


hold(session); assert run(one)                                       # there is room for both
free[0] = 10.; assert run(one)                                       # its models are in RAM already
assert run({"1": {"class_type": "LoadImage", "inputs": {"image": "a.png"}}}) and run({"1": {"class_type": "UNETLoader", "inputs": {"unet_name": "gone.safetensors"}}}) and run({})      # no models
assert run({**two, "9": {"class_type": "MAGI2HomeLoadModel", "inputs": {}}})        # ours plans its own RAM
assert not run(two) and not run(one)
hold(session); assert not run({**one, **two})                        # one of two is new
hold(session); real.free_ram_gb = lambda: 1 / 0; assert run(one | {"1": two["3"]}) is True      # nothing new: not even asked
run({}); assert run(two)                                             # a fault doesn't stop the Run
real.free_ram_gb = was
for file in place.iterdir(): file.unlink()
place.rmdir()
hold(session)
print("another workflow gets the RAM if its models need it")

# the trunk stays on the card only in a workflow of our nodes and ComfyUI's own: others may take the card without asking
G_ = importlib.import_module(O.__package__ + ".give_back")
nodes.NODE_CLASS_MAPPINGS["Strange"] = type("Strange", (), {"RELATIVE_PYTHON_MODULE": "custom_nodes.strange"})
load, usual, strange = ({"class_type": name, "inputs": {}} for name in ("MAGI2HomeLoadModel", "KSampler", "Strange"))
for graph, alone in (({"1": load, "2": usual}, True), ({"1": load, "2": strange}, False), ({"1": load}, True), ({"2": usual}, False), ({"1": load, "2": {"class_type": "gone"}}, True)):
    session.rests = object(), None, 1
    assert run(graph) and G_.alone is alone and bool(session.rests) is alone, graph
session.rests = None
del nodes.NODE_CLASS_MAPPINGS["Strange"]


# keep_ram off, and the run was stopped while the text was encoded: the experts were read ahead, and no sampler ran that could give them back
session.keep_ram = False
queue.currently_running[0] = "a clip"
queue.get_flags(); assert session.loader
queue.currently_running.clear()
queue.get_flags(); assert session.loader is None
session.keep_ram = True


# keep_ram
class Run(S.Session):
    numbers = None
    fails = False

    def run(self, text, noise=None, drive=None, levels=None, **k):
        hold(self)
        if self.fails:
            raise ValueError("stopped")
        return [(v.float(), s.float()) for v, s in noise] if drive is None else drive(lambda which, video, sound, a, b: (video * .1, sound * .1))


class Home(N.MAGI2HomeSampler):
    def _begin(self, model, **k):
        self.session = self.session or Run()
        self.keep_ram &= model.get("keep_ram", True)
        return self.session, {}

    def _end(self, session):
        assert session.loader
        return "report"


text = [[torch.rand(1, 6, 5120), {O.MARK: True, "pooled_output": None}]]
latent = O.MAGI2HomeEmptyLatent().make(192, 128, 1., 12.5, batch_size=2)[0]
session.close()
for sampler in ("euler", "heun"):
    for keep in (True, False, True):
        node = O.MAGI2HomeKSampler()
        node.home = Home()
        go = lambda: node.sample({"keep_ram": keep}, 1, 3, sampler, "simple", text, latent, 1., "balanced")
        go()
        assert (node.home.session.loader is not None) == keep and node.home.keep_ram
        node.home.session.fails = True
        try:
            go(); raise SystemExit("no error")
        except ValueError:
            pass
        assert (node.home.session.loader is not None) == keep
        node.home.session.close()
        home = Home()                                                # ComfyUI's own KSampler
        nodes.common_ksampler(O.sampling_model({"keep_ram": keep}, home=home), 1, 3, 1., sampler, "simple", text, text, latent)
        assert (home.session.loader is not None) == keep
        home.session.close()

R = G.MAGI2HomeRunTogether                                           # several clips: once, at the end
for keep in (True, False):
    it = R._mine("7")                                                # ComfyUI keeps this object
    home = it.home = Home()
    home.session = Run()

    def run(home, jobs, *a):
        hold(home.session)
        home._begin({"keep_ram": keep})
        return [], "report"
    T.run, G.look_ahead = run, lambda *a: None
    R.hidden = type("Hidden", (), dict(unique_id="7", prompt=None))
    R._jobs = staticmethod(lambda generations: [[]])
    R.execute({}, 0)
    assert (home.session.loader is not None) == keep
    home.session.close()
real = N.MAGI2HomeLoadModel.INPUT_TYPES()["optional"]
assert {"keep_ram", "resume"} <= set(real) and real["keep_ram"][1]["default"] is True
print("keep_ram off: given back after every run, also after an error; on: kept")
