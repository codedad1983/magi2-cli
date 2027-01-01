Write your prompt here. The text encoder Qwen3.5-27B turns it into what MAGI-2 reads: 5 to 35 s, 1 GB of card memory. An unchanged prompt is not encoded again, also after a restart.

Describe what happens, one thing after the other, what the camera does and what one hears. Put speech in quotation marks. *MAGI-2 Home Prompt* writes the prompt from single fields. [Examples](https://github.com/mamad8c/ComfyUI-MAGI2-Mamad/blob/main/docs/prompts.md)

- **`text_encoder`**: Qwen3.5-27B, as one file or as the folder with its parts. [All forms that work](https://github.com/mamad8c/ComfyUI-MAGI2-Mamad/blob/main/docs/weights.md#a-text-encoder-you-already-have). From any other folder: right-click the node, *Files from another folder*
- **`prompt`**: what happens in the clip. `{a|b}` picks one at random
- **`references`** (wire): the pictures, videos and sounds that the prompt calls `ref_1`, `ref_2` or `@Image1`, `@Video1`, `@Audio1`. Type `@` in the prompt to choose one
- **`keep`** (advanced, default on): keeps the encoded prompt, and the encoded pictures, videos and sounds of the workflow, in `magi2_home` in ComfyUI's user folder, at most 1.3 GB in all: after a restart they are there at once. Your words are not stored, but a picture can be made again from its file, so pictures, videos and sounds go after 7 days unused. off: nothing of this workflow is kept
- **`convert`** (advanced, default auto): names such as `<image_1>`, `[Image 1]` or `@图片1` become those that MAGI-2 knows, and the JSON of Sand.ai's prompt helper becomes headings. `off`: as before 2.9.0
- **`clip`** (wire): a Qwen3.5-27B from ComfyUI's *Load CLIP*, instead of `text_encoder`. ComfyUI keeps up to 18 GB of it in RAM
- **`negative`**: Experimental. What the picture should not show, such as `text, logo, subtitles`. Works with `cfg` 1 and with a LoRA for 8 steps. Empty: off. [How it works](https://github.com/mamad8c/ComfyUI-MAGI2-Mamad/blob/main/docs/workflows/negative.md)
- **`negative_strength`** (advanced): how strongly, 2.5 by default. 0: off
- **`negative_from`** (advanced, default 0.25): the part of the steps before it acts. 0: from the first step, which can change the whole scene

The prompt is placed inside the fixed Chinese text of Sand.ai's code. `text` also fits ComfyUI's own samplers. The encoded text of [MAGI-2-ComfyUI](https://github.com/alisson-anjos/MAGI-2-ComfyUI) and [ComfyUI-MAGI2Wrapper](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper) fits our samplers.
