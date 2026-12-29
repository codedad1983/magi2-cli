"""Every clip with its own settings: nodes that describe a generation, and one that runs up to 16 of them together."""
import copy
import weakref

from comfy_api.latest import io

from ..nodes import MAGI2HomeSampler, look_ahead
from .official import MAGI2HomeKSampler, MAGI2HomeKSamplerAdvanced, clip_fps
from .settings import SetupError, note

MOST = 100
KIND = "MAGI2_GENERATION"


class Generation:
    """Inputs of a sampler that has not run yet. make(home) runs it, and home decides where the model is computed."""
    def __init__(self, sampler, inputs):
        self.sampler, self.inputs = sampler, inputs

    def make(self, home):
        """(latent, samples), as the sampler gives them."""
        node = self.sampler()
        node.home = home
        latent, samples, _ = node.sample(**self.inputs)
        return latent, samples[0]

    def about(self):
        """For the report: seconds, steps and sampler."""
        i = self.inputs
        own = i.get("sigmas") is not None
        return dict(seconds=_length(i["latent_image"]), steps=f"{len(i['sigmas']) - 1 if own else i['steps']} steps",
                    sampler=(_name(i["sampler"]) if i.get("sampler") is not None else i["sampler_name"]) + ("" if own else " " + i["scheduler"]))


def _name(sampler):
    return getattr(getattr(sampler, "sampler_function", None), "__name__", type(sampler).__name__).removeprefix("sample_")


def _length(latent):
    video, sound = latent["samples"].unbind()[:2] if getattr(latent["samples"], "is_nested", False) else (latent["samples"], None)
    fps = clip_fps(video.shape[2], sound.shape[2]) if sound is not None else 12.5
    return f"{(video.shape[2] - 1) * 4 / fps:.3g} s"


class CustomGeneration(Generation):
    """The same for ComfyUI's SamplerCustomAdvanced."""
    def make(self, home):
        from comfy.latent_formats import Wan22
        from comfy_extras.nodes_custom_sampler import SamplerCustomAdvanced
        from .alisson import Samples
        from .inputs import NOTES
        for line in self.inputs["latent_image"].get(NOTES, ()):
            note(line)
        i = dict(self.inputs, guider=self._own(self.inputs["guider"], home))
        latent = SamplerCustomAdvanced.execute(i["noise"], i["guider"], i["sampler"], i["sigmas"], i["latent_image"])[0]
        if not getattr(latent["samples"], "is_nested", False):
            return latent, None
        video, sound = latent["samples"].unbind()[:2]
        raw = i["guider"].model_patcher.model.raw or [(Wan22().process_in(video.float())[0], sound[0].T.float().contiguous())]
        return latent, Samples.of(*raw[0], clip_fps(video.shape[2], sound.shape[2]), still=latent.get("magi2_still", 0), lead=latent.get("magi2_lead", 0))

    def about(self):
        i = self.inputs
        return dict(seconds=_length(i["latent_image"]), steps=f"{len(i['sigmas']) - 1} steps", sampler=_name(i["sampler"]))

    @staticmethod
    def _own(guider, home):
        """The guider with a model object of its own: several generations may share one MODEL, and each keeps notes on it while it runs."""
        patcher = getattr(guider, "model_patcher", None)
        if not hasattr(getattr(patcher, "model", None), "home"):
            raise SetupError("The guider holds another model. Connect MODEL of 'MAGI-2 Home for KSampler' to it.")
        guider, patcher, model = copy.copy(guider), patcher.clone(), copy.copy(patcher.model)
        model._modules = {name: copy.deepcopy(part) for name, part in model._modules.items()}
        model.home, model.settings, model.raw, model.progress = home, dict(model.settings), None, None
        patcher.model, guider.model_patcher = model, patcher
        return guider


class MAGI2HomeGeneration(MAGI2HomeKSampler):
    RETURN_TYPES, RETURN_NAMES, OUTPUT_IS_LIST = (KIND,), ("generation",), (False,)
    OUTPUT_TOOLTIPS = ("For 'MAGI-2 Home Run Together'.",)
    FUNCTION = "describe"
    DESCRIPTION = "One clip for 'MAGI-2 Home Run Together', with the inputs of KSampler. Computes nothing by itself."
    SAMPLER = MAGI2HomeKSampler

    def __init__(self):
        pass

    def check_lazy_status(self, positive=None, node_id=None, graph=None, **others):
        look_ahead(graph, node_id)
        return [] if positive is not None else ["positive"]

    def describe(self, node_id=None, graph=None, **inputs):
        look_ahead(graph, node_id)
        return (Generation(self.SAMPLER, inputs),)


class MAGI2HomeGenerationAdvanced(MAGI2HomeGeneration):
    DESCRIPTION = "One clip for 'MAGI-2 Home Run Together', with the inputs of KSampler (Advanced). Computes nothing by itself."
    SAMPLER = MAGI2HomeKSamplerAdvanced

    @classmethod
    def INPUT_TYPES(cls):
        return MAGI2HomeKSamplerAdvanced.INPUT_TYPES()


class MAGI2HomeGenerationCustom:
    CATEGORY = "MAGI-2 Home"
    RETURN_TYPES, RETURN_NAMES, OUTPUT_TOOLTIPS, FUNCTION = (KIND,), ("generation",), MAGI2HomeGeneration.OUTPUT_TOOLTIPS, "describe"
    DESCRIPTION = "One clip for 'MAGI-2 Home Run Together', with the inputs of SamplerCustomAdvanced. Computes nothing by itself."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"noise": ("NOISE",), "guider": ("GUIDER", {"tooltip": "With MODEL of 'MAGI-2 Home for KSampler'."}), "sampler": ("SAMPLER",), "sigmas": ("SIGMAS",), "latent_image": ("LATENT",)}}

    def describe(self, **inputs):
        return (CustomGeneration(None, inputs),)


class MAGI2HomeRunTogether(io.ComfyNode):
    _made, _of = weakref.WeakSet(), weakref.WeakValueDictionary()

    def __init__(self):
        """ComfyUI keeps this object until another workflow runs or the memory is freed. So does the RAM that its session holds."""
        super().__init__()
        self.home = MAGI2HomeSampler()
        self._made.add(self)

    @classmethod
    def _mine(cls, node_id):
        it = cls._of.get(node_id)
        if it is None:
            it = next((x for x in cls._made if x not in set(cls._of.values())), None) or cls()
            cls._of[node_id] = it
        return it

    @staticmethod
    def _about(name, generation):
        try:
            return generation.about()
        except (SetupError, ValueError) as e:
            raise SetupError(f"Generation {name.rsplit('_', 1)[1]}: {e}") from None

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MAGI2HomeRunTogether", display_name="MAGI-2 Home Run Together", category="MAGI-2 Home",
            description="Runs several generations at once. They share the reading of the model, which saves time where the SSD is the brake. Every one keeps its own size, length, steps and sampler.",
            inputs=[io.Autogrow.Input("generations", template=io.Autogrow.TemplateNames(io.Custom(KIND).Input("generation"), names=[f"generation_{i}" for i in range(1, MOST + 1)], min=1),
                                      tooltip="A new slot appears when the last one is connected."),
                    io.Int.Input("at_once", default=0, min=0, max=MOST, advanced=True, tooltip="How many clips are computed at once. The next one starts when one is finished. 0: the number that is fastest and fits on the card. Your own number is always tried first. If the card's memory runs out, fewer are computed at once.")],
            outputs=[io.Latent.Output(display_name="latents", is_output_list=True, tooltip="One per clip, in the order of the inputs. One 'MAGI-2 Home Decode' is enough for all. A generation that failed is missing here, and the report says so."),
                     io.String.Output(display_name="report", tooltip="One line per generation, and what the whole run took. Connect 'Preview as Text'."),
                     io.Custom("MAGI2_SAMPLES").Output(display_name="for other MAGI-2 packs", is_output_list=True, tooltip="The same clips, for the decoders of other MAGI-2 packs.")],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt])

    @classmethod
    def execute(cls, generations, at_once):
        from comfy import model_management as mm
        from comfy.utils import ProgressBar
        from .preview import Player
        from .together import run
        node_id = cls.hidden.unique_id
        look_ahead(cls.hidden.prompt, node_id)
        jobs = [(int(name.rsplit("_", 1)[1]), it.make, cls._about(name, it)) for name, it in sorted(generations.items(), key=lambda pair: int(pair[0].rsplit("_", 1)[1])) if it is not None]
        bar = ProgressBar(1, node_id=node_id)
        try:
            with Player(node_id, many=len(jobs)) as player:
                results, report = run(cls._mine(node_id).home, jobs, True, at_once, node_id, mm.throw_exception_if_processing_interrupted, lambda done, total: bar.update_absolute(done, total), player)
        finally:
            mm.soft_empty_cache()
        return io.NodeOutput([latent for latent, _ in results], report, [samples for _, samples in results])


NODE_CLASS_MAPPINGS = {c.__name__: c for c in (MAGI2HomeGeneration, MAGI2HomeGenerationAdvanced, MAGI2HomeGenerationCustom, MAGI2HomeRunTogether)}
NODE_DISPLAY_NAME_MAPPINGS = {"MAGI2HomeGeneration": "MAGI-2 Home Generation", "MAGI2HomeGenerationAdvanced": "MAGI-2 Home Generation (Advanced)", "MAGI2HomeGenerationCustom": "MAGI-2 Home Generation (Custom)",
                              "MAGI2HomeRunTogether": "MAGI-2 Home Run Together"}
