Writes the prompt from single fields and menus, in the order that suits MAGI-2. Empty fields are left out.

**Examples** fills the fields with one of twelve scenes, for you to change. *Back to my text* in the same menu undoes it.

Connect `prompt` to *Text Encode*, and *Preview as Text* to read it.

- **`scene`**: the place, the light, and who is there: age, hair, clothes. References are called `ref_1`, `ref_2`, or `@Image1`, `@Video1`, `@Audio1`
- **`what_happens`**: one thing after the other. One or two actions fit into 5 seconds. For several scenes, start each one on a new line: `Shot 1. …`
- **`camera`**: "stays still", "follows her from behind"
- **`speech`**: one line for each speaker, `The woman (whispering): They are hard to spot.` The quotation marks are added. About 12 words fit into 5 seconds
- **`sounds`**: what one hears besides the voices
- **`music`** (default none): none writes "No music." For music of your own, choose `described in sounds` and describe it there
- **`style`**: "realistic", "hand-drawn cartoon"
- **`from_assistant`**: a finished prompt from an AI assistant, or the JSON of Sand.ai's prompt helper. It is used instead of all other fields. Give your assistant [this text](https://github.com/mamad8c/ComfyUI-MAGI2-Mamad/blob/main/docs/prompt-assistant.txt)
- **`layout`** (default sentences): sentences writes running text. headings puts the fields under the headings of Sand.ai's prompt helper, one scene for each paragraph or `Shot` of `what_happens`

The menus write their words into the prompt. *as written* (default) adds nothing. What you typed yourself comes after them.

- **`shot`**: how close the camera is, and from where it looks
- **`camera_moves`**: stays still, comes closer, follows, circles …
- **`light`**: daylight, window, evening sun, neon …
- **`look`**: natural, cinema, phone video, cartoon, clay figures …
- **`sound`**: what one hears in the background, *no music*, or music. With music chosen here, `music` no longer writes "No music."

**Timeline** (experimental): what happens, what is said and what the camera does at which second.

- **+ Action**, **+ Speech**, **+ Camera** add a block. Drag it to move it, drag its ends to stretch it, double-click it to write its words. **+ Cut** begins another shot
- The length comes from *Empty Latent* or the sampler. If neither is found, type the seconds
- A striped speech block has more words than fit into its time: about 2.5 a second in English
- Keyboard: Tab to a block, ← → move it, ↑ ↓ change its length, with Shift 1 s at a time, Enter writes, Delete removes it
- **Show prompt** shows the finished prompt
- **As text** shows the field `timeline`, for copying or for a wire: `10 s`, `6 cut`, `0-3 action: She opens the door`, one per line

The fields above stay in use: `scene` for the place, `what_happens` for the whole clip, `speech` for lines without a fixed time. With the first block, `layout` changes to headings, the form MAGI-2 was trained with. With sentences, the timeline becomes `Shot 1 (0-6 s): …`

[Five prompts to copy](https://github.com/mamad8c/ComfyUI-MAGI2-Mamad/blob/main/docs/prompts.md#five-prompts-to-copy)
