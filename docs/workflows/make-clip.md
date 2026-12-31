# From the command line

Makes clips without the browser: one, or a whole list overnight. ComfyUI must be running.

## One clip

In the folder `custom_nodes/ComfyUI-MAGI2-Mamad`:

```sh
python make_clip.py "A red wooden cube rolls down a ramp and lands on felt. Close camera. A soft thud."
```

It uses the workflow [Text to video](text-to-video.md) and says where the clip lies. ComfyUI at another address: add `--server http://ADDRESS:8188`.

## A list of prompts

Write one prompt per line into a text file:

```sh
python make_clip.py --batch prompts.txt > overnight.log 2>&1
```

The clips are made one after the other. If one fails, the others go on. The log names the file or the fault of each. The file names hold the line number.

## Your own workflow

1. In ComfyUI, set up size, length, seed, LoRA and references.
2. Export it: *File*, *Export (API)*.
3. Name the file:

```sh
python make_clip.py --workflow my-workflow-api.json --batch prompts.txt
```

If it has several prompts, say which one to fill, by node number and input: `--prompt-field 12 prompt`. For *MAGI-2 Home Prompt*, the input is `from_assistant`.

`python make_clip.py --help` shows all options.

Inside ComfyUI, [*Night List*](night-list.md) does it without a command line.
