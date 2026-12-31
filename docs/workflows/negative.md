# A negative prompt

Experimental. A negative prompt says what the picture should not show. It works with `cfg` 1 and with a LoRA for 8 steps, and the model still runs only once per step.

1. In *Text Encode*, write it into `negative`, for example `text, logo, subtitles`: names of things, without "no". Empty: off.
2. Press Run.

The wire `negative` of the sampler is something else: it works only with a `cfg` other than 1, which computes every step twice.

## Settings

| Setting | What to do |
|---|---|
| `negative_strength` ᴬ | 2.5. Higher if the thing still appears, lower if colors or shapes suffer. 0: off |
| `negative_from` ᴬ | 0.25: it begins after a quarter of the steps. 0: from the first step, if the thing still appears. It can then change the whole scene |

ᴬ: under *Show advanced inputs*

## What it does

Only the picture is pushed away from the negative prompt, not the sound. By default it works in steps 3 to 6 of 8, or 5 to 12 of 16: people, places and movement come from the prompt alone. The negative prompt goes through the model beside the clip, as a few more tokens.

It works with every method of *Attention*, with references, several prompts and *Small Steps*. For several prompts, give each its own *Text Encode* and connect them to *Join Texts*.

It is left out, and the report says so:

- in clips that are computed in pieces, because the card is too small for the whole clip. Make the clip smaller or shorter
- in *Run Together*

*New Sound* and *Refiner* don't use it.
