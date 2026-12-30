# Development

## Files

| Place | Content |
|---|---|
| `nodes.py` | *Load Model*, *Load LoRA*, *Text Encode*, *Decode*, the sampler of version 1 |
| `nodes_estimate.py`, `web/estimate.js`, `web/panel.js` | *Time Estimate* |
| `engine/official.py` | the samplers, *for KSampler*, *Empty Latent* |
| `engine/texts.py`, `engine/kept_texts.py` | several prompts; encoded prompts kept for the next start |
| `prompt_node.py` | *Prompt* |
| `engine/inputs.py`, `engine/references.py`, `engine/many_references.py` | first and last picture, own sound, references |
| `attention_node.py`, `web/fold.js`, `engine/sparse.py`, `engine/mamad.py`, `engine/mamad_any.py`, `engine/mamad_check.py` | *Attention*: Spark, Sol and Mamad-Attn |
| `engine/continued.py` | *Continue Clip*, and *Decode* for a continued clip |
| `engine/scenes.py` | *Scenes* and *Save Scene*: which scene comes next, its files, joining them |
| `engine/frames.py`, `engine/ear_vae.py`, `engine/rescue.py` | decoding pictures and sound, saving a clip whose decoding failed |
| `engine/shown.py` | *Save Clip*: the line below the picture, and the settings in the file |
| `join_node.py`, `engine/join.py` | *Join Clips* |
| `try_node.py`, `engine/try_values.py`, `web/try_values.js` | *Try Values* |
| `latent_node.py`, `engine/latent_file.py` | *Save Latent*, and ComfyUI's own *Save Latent* and *Load Latent* for clips with sound |
| `engine/session.py` | one run: checks, planning, new tries, what stays in RAM |
| `engine/settings.py`, `engine/plan.py` | what fits the PC, bits per step |
| `engine/parts.py` | a clip computed in pieces |
| `engine/small.py` | the first steps at a smaller size |
| `engine/give_back.py` | giving the RAM back: ComfyUI's buttons, `keep_ram` |
| `engine/resume.py` | going on after a cancel or a crash |
| `engine/loader.py`, `engine/pieces.py` | choosing and reading the experts |
| `engine/model.py`, `engine/trunk.py`, `engine/lora.py` | the layers, those that wait in RAM, LoRAs |
| `engine/kernels.py`, `engine/experts.py`, `kernels/` | the card's programs and their sources |
| `engine/estimate.py`, `engine/measure.py` | the formula of the time estimate, *Measure this PC* |
| `engine/alisson.py` | wires to the two other MAGI-2 packs |
| `refiner_node.py`, `engine/refiner.py` | *Refiner* |
| `installer.py`, `install_windows.bat` | installing the nodes and the weights |
| `engine/one_size.py`, `engine/qtip.py` | reading Alissonerdx's weights |
| `engine/generations.py`, `engine/together.py` | clips with different settings in one run |
| `engine/selftest.py`, `engine/report.py`, `engine/system.py` | self-test, report, differences between Linux and Windows |
| `engine/download.py`, `web/download.js`, `download.py`, `download_windows.bat` | the list of all files with links and SHA-256, and their download |
| `engine/updates.py`, `web/updates.js` | says when a new version is out and installs it. `MAGI2_HOME_CHANGELOG` makes it read another changelog: a file or an address, for a look |
| `web/reload.js` | after an update and a restart: asks to reload the page that stayed open |
| `web/messages.js`, `web/what_now.js` | messages on the page; the line and buttons under a node that stopped |
| `web/finished.js`, `engine/time_left.py` | the time left in the browser tab, tone and notification |
| `web/discord.js` | *Copy for Discord* |
| `web/continued.js`, `web/better_join.js`, `web/faster_decode.js` | *Continue Clip*, *Scenes* and *Decode* from an older workflow: the values of then, and one press for the better ones |
| `web/idea.js`, `web/scenes.js` | the written prompt in *Idea*; a box for each scene in *Idea* and *Scenes*, and how far each one is |
| `web/shapes.js` | `shape` and `size` in *Empty Latent* |
| `web/fold.js`, `web/templates.js`, `workflows/*.jpg` | *More settings* on every node; the order and the pictures of the example workflows |
| `web/docs/` | the help pages of the nodes |
| `web/words.js`, `web/words/`, `locales/words.py` | the page's buttons and messages in other languages. A new text in `web/` goes through `say("Close")`, with a value ``say`Step ${n}` ``; `python3 locales/words.py` lists what has no translation or no `say()` |

## Tests

Run them in the folder of the pack, with ComfyUI's Python. `test_sound.py` needs a model file, the sound decoder. Tests that are not listed say in their first lines what they need.

| Test | Needs |
|---|---|
| `python tests/test_alisson.py` | |
| `python tests/test_clips.py` | |
| `python tests/test_estimate.py` | |
| `python tests/test_estimate_node.py` | |
| `python tests/test_find.py` | |
| `python tests/test_download.py` | |
| `python tests/test_updates.py` | |
| `python tests/test_qtip_mix.py` | |
| `python tests/test_workflows.py` | |
| `node tests/test_discord.mjs` | Node.js instead of Python |
| `node tests/test_finished.mjs`, `node tests/test_shapes.mjs` | Node.js instead of Python |
| `node tests/test_clip_handles.mjs` | Node.js instead of Python |
| `node tests/test_panel_height.mjs` | Node.js instead of Python |
| `python tests/test_shown.py` | FFmpeg and Node.js |
| `python tests/test_join.py COMFYUI` | ComfyUI's folder |
| `python tests/test_try_values.py`, `node tests/test_try_values.mjs` | Python and Node.js |
| `python tests/test_registry.py` | Git |
| `python tests/test_time_left.py` | |
| `python tests/test_workflows.py COMFYUI` | ComfyUI's folder |
| `python tests/test_lora.py` | |
| `python tests/test_attention.py` | |
| `python tests/test_last.py` | |
| `python tests/test_plan.py` | |
| `python tests/test_prompt.py` | |
| `python tests/test_parts.py` | |
| `python tests/test_repeat.py` | |
| `python tests/test_ready.py` | |
| `python tests/test_shapes.py` | |
| `python tests/test_when.py` | |
| `python tests/test_trouble.py` | |
| `python tests/test_preview.py` | |
| `python tests/test_pictures.py` | |
| `python tests/test_frames.py COMFYUI` | ComfyUI's folder |
| `python tests/test_continue.py COMFYUI` | ComfyUI's folder |
| `python tests/test_scenes.py COMFYUI` | ComfyUI's folder |
| `python tests/test_rescue.py COMFYUI` | ComfyUI's folder |
| `python tests/test_latent_file.py COMFYUI` | ComfyUI's folder |
| `python tests/test_notes.py COMFYUI` | ComfyUI's folder |
| `python tests/test_rates.py COMFYUI` | ComfyUI's folder |
| `python tests/test_give_back.py COMFYUI` | ComfyUI's folder |
| `python tests/test_refiner.py COMFYUI` | ComfyUI's folder; also runs without it, then without the node |
| `python tests/test_limits.py COMFYUI` | ComfyUI's folder |
| `python tests/test_kept_texts.py COMFYUI` | ComfyUI's folder |
| `python tests/test_references.py COMFYUI` | ComfyUI's folder |
| `python tests/test_alike.py COMFYUI` | ComfyUI's folder |
| `python tests/test_sound.py COMFYUI ear_vae.pyt` | ComfyUI's folder and the sound decoder |
| `python tests/test_own_sound.py COMFYUI ear_vae.pyt` | the same; also runs without the sound decoder |
| `python tests/test_files.py FOLDER` | an empty folder |
| `python tests/test_trunk.py FOLDER` | an empty folder |
| `python tests/test_loader.py FOLDER` | an empty folder, for a made-up weights file |
| `python tests/test_session.py FOLDER` | the folder that `test_loader.py` filled |
| `python tests/test_resume.py FOLDER` | the same folder |
| `python tests/test_small.py FOLDER` | the same folder |
| `python tests/test_together.py FOLDER` | the same folder |
| `python tests/test_race.py FOLDER` | the same folder, and 2 GB of the card |
| `python tests/card_check.py` | the card, for about two minutes |
| `python tests/windows_check.py` | the card. Also runs on Linux |

### A new input or choice

Run `python tests/test_workflows.py COMFYUI 2.7.0` with the number of the version that will bring it. This adds it to `tests/inputs.json` and writes the needed version into the notes of the example workflows. In a note whose number changed, say what is new.

## Building the kernels

Only after a change in `kernels/`. It needs Linux, gcc, mingw-w64, PyTorch with Triton and the CUDA toolkit 12.8 or newer:

```bash
sh kernels/build.sh /path/to/nvcc
```

## Repeating our times

1. Restart ComfyUI.
2. Open `magi2_home_t2v` and enter the prompt of a [sample](../../samples/README.md). Leave every other setting as it is: seed 42, 16 steps, 896×512, 5 seconds, `quality` at `balanced`.
3. Press Run. Our times run from this moment to the finished MP4.
4. Compare the step times and the SSD speed in the [report](report.md) with [Results](../results.md#clips).

For "24 GB" on a card with 32 GB, another program held the rest. A container limited the RAM.
