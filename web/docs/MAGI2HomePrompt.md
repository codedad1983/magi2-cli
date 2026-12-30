Writes the prompt from single fields, in the order that suits MAGI-2. Empty fields are left out.

Connect `prompt` to *Text Encode*, and *Preview as Text* to read it.

- **`scene`**: the place, the light, and who is there: age, hair, clothes. References are called `ref_1`, `ref_2`, or `@Image1`, `@Video1`, `@Audio1`
- **`what_happens`**: one thing after the other. One or two actions fit into 5 seconds. For several scenes, start each one on a new line: `Shot 1. …`
- **`camera`**: "stays still", "follows her from behind"
- **`speech`**: one line for each speaker, `The woman (whispering): They are hard to spot.` The quotation marks are added. About 12 words fit into 5 seconds
- **`sounds`**: what one hears besides the voices
- **`music`** (default none): none writes "No music." For music of your own, choose `described in sounds` and describe it there
- **`style`**: "realistic", "hand-drawn cartoon"
- **`from_assistant`**: a finished prompt from an AI assistant, or the JSON of Sand.ai's prompt helper. It is used instead of all other fields. [A text to give to your assistant](https://github.com/mamad8c/ComfyUI-MAGI2-Mamad/blob/main/docs/prompt-assistant.txt)
- **`layout`** (default sentences): sentences writes running text. headings puts the fields under the headings of Sand.ai's prompt helper, one scene for each paragraph or `Shot` of `what_happens`

[Five prompts to copy](https://github.com/mamad8c/ComfyUI-MAGI2-Mamad/blob/main/docs/prompts.md#five-prompts-to-copy)
