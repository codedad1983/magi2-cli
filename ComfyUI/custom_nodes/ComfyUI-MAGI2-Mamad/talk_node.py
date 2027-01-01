"""'MAGI-2 Home Talk': one picture and a recording, or a line to say, become a person who speaks. It writes the scenes for 'MAGI-2 Home Scenes'. A long recording is cut at its pauses."""
from .engine import talk as T
from .engine.settings import SetupError
from .nodes import _say

RECORDING, VOICE = USES = "play the recording", "only use its voice"
SIZES = {"640 x 368": 640 * 368, "896 x 512": 896 * 512, "1280 x 720": 1280 * 720}
SPARE = 1.                                                           # seconds of silence after the recording: a scene is made a little longer than it is shown


class MAGI2HomeTalk:
    CATEGORY = "MAGI-2 Home"
    RETURN_TYPES = ("STRING", "AUDIO", "INT", "INT", "MAGI2_REFERENCES", "MAGI2_REF_LATENTS")
    RETURN_NAMES = ("scenes", "guide_audio", "width", "height", "references", "ref_latents")
    OUTPUT_TOOLTIPS = ("For 'scenes' of 'MAGI-2 Home Scenes'.", "For 'guide_audio' of 'MAGI-2 Home Scenes'. Empty without a recording to play.", "For 'width' of 'MAGI-2 Home Scenes'.", "For 'height' of 'MAGI-2 Home Scenes'.",
                       "For 'MAGI-2 Home Text Encode'. Only with 'only use its voice'.", "For 'ref_latents' of the sampler. Only with 'only use its voice'.")
    FUNCTION = "make"
    EXPERIMENTAL = True
    DESCRIPTION = "Experimental. The person in your picture speaks your recording, or your words. A long recording is cut at its pauses into scenes. Connect 'MAGI-2 Home Scenes'."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "picture": ("IMAGE", {"tooltip": "The person who speaks, seen from the front. The clip takes the shape of this picture."}),
            "words": ("STRING", {"multiline": True, "default": "", "placeholder": "The words that are said", "tooltip": "With a recording: what is said in it. The lips then follow better. Without one: the model speaks these words. A line --- begins the next scene."}),
            "manner": (list(T.MANNER), {"default": T.NATURAL, "tooltip": "How the person speaks: face, gestures and, without a recording, the voice."}),
            "size": (list(SIZES), {"default": "896 x 512", "tooltip": "How large the clip gets, in the shape of your picture. Larger: more detail, takes longer and needs more of the card's memory."}),
        }, "optional": {
            "audio": ("AUDIO", {"tooltip": "A recording of one person who speaks, without music. Not connected: the model speaks your words with a voice of its own."}),
            "recording": (list(USES), {"default": RECORDING, "tooltip": "play the recording: the clip has this sound, unchanged. only use its voice: the voice says the words you typed."}),
            "person": ("STRING", {"default": "The person in the first picture", "advanced": True, "tooltip": "Who speaks. With several people in the picture, for example: The woman with the red scarf."}),
            "more": ("STRING", {"multiline": True, "default": "", "advanced": True, "placeholder": "What else happens", "tooltip": "Added to the prompt of every scene. For example: Snow falls behind her."}),
            "longest_scene": ("FLOAT", {"default": 15.0, "min": 1.0, "max": 3600.0, "step": 1.0, "round": 0.1, "advanced": True, "tooltip": "A longer recording is cut at its pauses into scenes of at most this many seconds. Lower: needs less of the card's memory. Without a pause, a scene gets longer, so that no word is cut."}),
            "words_per_second": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 20.0, "step": 0.1, "round": 0.01, "advanced": True, "tooltip": "Without a recording to play: how fast the person speaks, which decides the length. Higher: a shorter clip. 0: automatic, 1.8 to 2.9 by manner."}),
        }, "hidden": {"node_id": "UNIQUE_ID"}}

    def make(self, picture, words, manner, size, audio=None, recording=RECORDING, person="", more="", longest_scene=15., words_per_second=0., node_id=None):
        say, references, latents, guide = _say(node_id), None, None, None
        height, width = picture.shape[1:3]
        width, height = T.size(width, height, SIZES[size])
        own, more = T.sees(more)
        parts = T.typed(words)
        if audio is not None and not audio["waveform"].shape[-1]:
            raise SetupError("The recording is empty. Choose another one in 'Load Audio'.")
        if audio is not None and recording == RECORDING:
            import torch
            wave, rate = audio["waveform"][:1].detach().float().cpu(), int(audio["sample_rate"])
            seconds = wave.shape[-1] / rate
            found, spoken = T.pauses(wave[0].numpy(), rate)
            spans = T.cuts(found, seconds, longest_scene)
            said = parts if len(parts) == len(spans) else T.share(" ".join(parts), [spoken(a, b) for a, b in spans]) if parts else [""] * len(spans)
            guide = {"waveform": torch.nn.functional.pad(wave, (0, max(0, round((spans[-1][1] + SPARE) * rate) - wave.shape[-1]))), "sample_rate": rate}
            made = [(b - a, w) for (a, b), w in zip(spans, said)]
            line = f"{seconds:.1f} s of speech" + (f", cut at its pauses into {len(spans)} scenes: {', '.join(f'{s:.1f}' for s, _ in made)} s" if len(spans) > 1 else "")
            long = max(b - a for a, b in spans)
            if len(parts) > 1 and len(parts) != len(spans):
                line += f". Your words have {len(parts)} parts, so they were shared out by the length of the speech"
            if seconds > longest_scene and long > longest_scene + T.MOMENT + T.GRID:
                line += f". There is no pause in {long:.1f} s, so that scene is longer than longest_scene"
        else:
            if not parts:
                raise SetupError("Type the words that the voice should say, or set 'recording' to 'play the recording'." if audio is not None else "Connect a recording to 'audio', or type the words to say.")
            made = [(s, w) for w, s in T.lines(words, longest_scene, words_per_second or T.MANNER.get(manner, T.MANNER[T.NATURAL])[2])]
            line = f"{sum(s for s, _ in made):.1f} s for your words" + (f", in {len(made)} scenes" if len(made) > 1 else "")
            if audio is not None:
                from .engine import references as R
                from .engine.inputs import MAGI2HomeEncodeReferences
                references = R.add(None, audio=audio, cut=True, say=say)
                latents, = MAGI2HomeEncodeReferences().encode(references, None)
                line += ", with the voice of your recording"
        text = T.scenes([(s, T.prompt(w, manner, person, more, i == 0, latents is not None)) for i, (s, w) in enumerate(made)], own, audio is not None, guide is None)
        say(f"{line}. {width} x {height}")
        return {"ui": {"magi2_talk": [{"scenes": text, "width": width, "height": height}]}, "result": (text, guide, width, height, references, latents)}


NODE_CLASS_MAPPINGS = {"MAGI2HomeTalk": MAGI2HomeTalk}
NODE_DISPLAY_NAME_MAPPINGS = {"MAGI2HomeTalk": "MAGI-2 Home Talk"}
