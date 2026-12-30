Encodes the prompt with Qwen3.5-27B: 5 to 35 s, 1 GB of card memory. An unchanged prompt is not encoded again, also after a restart.

Describe what happens, one thing after the other, what the camera does and what one hears. Put speech in quotation marks. *MAGI-2 Home Prompt* writes the prompt from single fields. [Examples](https://github.com/mamad8c/ComfyUI-MAGI2-Mamad/blob/main/docs/prompts.md)

- **`text_encoder`**: the Qwen3.5-27B file
- **`prompt`**: the clip. `{a|b}` picks one at random
- **`references`** (wire): the pictures, videos and sounds that the prompt calls `ref_1`, `ref_2` or `@Image1`, `@Video1`, `@Audio1`
- **`keep`** (*More settings*): keeps the encoded prompt in `magi2_home/texts` in ComfyUI's user folder, at most 300 MB in all. Your words are not stored, only the numbers made from them

The prompt is placed inside the fixed Chinese text of Sand.ai's code. `text` also fits ComfyUI's own samplers. The encoded text of [MAGI-2-ComfyUI](https://github.com/alisson-anjos/MAGI-2-ComfyUI) and [ComfyUI-MAGI2Wrapper](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper) fits our samplers.
