"""What the model can compute runs as it was typed; what cannot work stops and says what to do.
python tests/test_limits.py COMFYUI, without a card and without weights"""
import asyncio, importlib, os, sys
ROOT, COMFY = os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.abspath(sys.argv[1])
sys.path.insert(0, COMFY); os.chdir(COMFY); sys.argv = ["main.py"]
from comfy.cli_args import args
args.cpu = True
import numpy as np
import torch
import nodes
assert asyncio.run(nodes.load_custom_node(ROOT)), "the nodes did not load"
O = sys.modules[nodes.NODE_CLASS_MAPPINGS["MAGI2HomeEmptyLatent"].__module__]
N, S, R, Small, System, T = (importlib.import_module(O.__package__.removesuffix(".engine") + "." + name) for name in ("nodes", "engine.settings", "engine.references", "engine.small", "engine.system", "engine.texts"))


def stops(f, *words):
    try:
        f()
    except Exception as e:
        assert all(w in str(e) for w in words), e
        return
    raise SystemExit(f"no error: {words}")


# RAM: as typed. More than the PC has becomes auto, and the report says it
index = {"side_bytes": 100000}
S.L.slot_size, S.RAM_WAIT = lambda index: 4 << 20, 0.
S.whole_ram_gb, S.free_ram_gb, S.lockable_gb = lambda: (64., False), lambda: 30., lambda share=.4: float("inf")
S.told(); S.check_ram(40., index); assert "Trying anyway" in S.told()[0]
assert S.ram_there(80., index) is None and S.ram_there(40., index) == 40. and S.ram_there(None, index) is None and S.ram_line(80., 20., index) == "ram_gb 80: this PC has 64 GB, 20 are used."
assert "this clip needs 70. Trying anyway" in S.ram_line(80., 0., index, 70.)
S.check_ram(80., index, auto=True); S.told()
S.check_ram(10., index, away_gb=70.); assert "Trying anyway" in S.told()[0]                      # the layers need it, not ram_gb

# a slow SSD: the slot is only suspected at the speeds of an NVMe SSD
assert [bool(S.half_slot(x)) for x in (.5, .89, .9, 1.7, 2.4, 2.5, 3.3)] == [False, False, True, True, True, False, False] and "x4 in the BIOS" in S.half_slot(1.7)

# tiny references
assert R.video_size(8, 8) == (16, 16) and R.video_size(896, 512) == (896, 512)
assert R.fit_video(np.zeros((3, 6, 9, 3), np.uint8), 12.5).shape == (5, 16, 16, 3)
sound = lambda n: R.sound({"waveform": torch.ones(1, 1, n) * .01, "sample_rate": 44100})
wave = R.fit_sound(sound(100)); assert wave.shape == (2, 1024) and bool((wave[:, :100] > 0).all()) and not bool(wave[:, 100:].any())
assert R.fit_sound(sound(2048)).shape == (2, 2048)
stops(lambda: R.fit_sound(sound(0)), "empty")

# Small Steps with sigmas that begin below 1, in the old sampler: the noise is what it starts from
made = Small.for_clips([Small.Choice(2, .5, None)], torch.randn(1, 48, 3, 16, 16), None, ((.9, .6, .3, 0.), (.8, .5, .2, 0.)), [torch.zeros(4, 64)], {}, (7., 3.), torch.device("cpu"))
assert made.steps == 2 and made.states[0][0].shape == (48, 3, 8, 8) and .8 < float(made.states[0][0].std()) < 1.2

# the lists, and the smallest clip
assert [o.key for o in T.MAGI2HomeTextEncodeSeveral.define_schema().inputs[1].options] == [str(n) for n in range(2, 33)]
assert N.MAGI2HomeDecode.INPUT_TYPES()["optional"]["video"][0][-1] == "100"
assert O.MAGI2HomeEmptyLatent().make(16, 16, .2, 12.5)[0]["samples"].unbind()[0].shape[-2:] == (1, 1)

# Windows: advice stays advice, a fault names the test
System.WINDOWS = True


def said(e):
    @System.names_the_test
    def f():
        raise e
    try:
        f()
    except Exception as e:
        return str(e)


assert said(S.SetupError("bits: write auto.")) == "bits: write auto." and "windows_check.py" in said(OSError("x")) and "not tested" not in said(OSError("x"))
print("typed values are used as typed; what cannot work says what to do")
