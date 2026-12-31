# With other MAGI-2 nodes

This page shows where everything is here, node by node, if you come from:

- [MAGI-2-ComfyUI](https://github.com/alisson-anjos/MAGI-2-ComfyUI) by Alissonerdx: [here](#coming-from-alissonerdxs-pack)
- [ComfyUI-darkshark-MAGI2](https://github.com/darkshark9/ComfyUI-darkshark-MAGI2) by darkshark: [here](#coming-from-darksharks-pack)

To open a workflow made for one of them, press one button: [Workflows made for other nodes](from-other-nodes.md).

All packs can be installed at the same time. The nodes of Alissonerdx and mesmerlord [can be mixed with ours](#mix-the-nodes).

## Coming from Alissonerdx's pack

1. Keep your files where they are. *Load Model* lists the ones in `models/diffusion_models` and `models/magi2`, also in subfolders. For any other place, right-click the node: [*Files from another folder*](../faq.md#i-have-the-files-already-can-they-stay-where-they-are).
2. Drop your workflow or video on ComfyUI and press **Use MAGI-2 Mamad's nodes**. Or open *Templates*, search for *magi*, take [the workflow that matches yours](#workflows) and copy your prompt.
3. Press Run. `@Image1`, `@Video1` and `@Audio1` work here too.

The same seed gives another clip.

### Files

| You have | Here |
|---|---|
| QTIP, QTIP 1.5-Mix, W4A8, EntroPack; one file or in parts | choose it in *Load Model* |
| LatentFlow | choose the folder `lf_progressive` in *Load Model*, [experimental](../weights.md#latentflow) |
| `qwen3.5_27b_w4a8_int.safetensors` | the same file |
| DMD2 LoRAs | the same files |
| refiner and its LoRA | the same files |
| EAR_VAE | the same folder, found by itself |
| the small decoder for the preview | the same file, found by itself |
| `Wan2.2_VAE.pth` | *Load VAE* lists it too. Our download brings `wan2.2_vae.safetensors` |
| Qwen tokenizer | not needed |

[Our own weights](../weights.md) are optional.

### Node by node

Our names begin with *MAGI-2 Home*. ᴬ: under *Show advanced inputs*.

**Load Model** → *Load Model*

| There | Here |
|---|---|
| `model` | `model`. auto takes the best one you have |
| `ram_gb` | `ram_gb`. 0: automatic |
| `vram_cache_gb` | `card_gb` ᴬ. -1: automatic |
| `vram_preset` | automatic. By hand: `keep_free_gb` ᴬ, `trunk_layers` ᴬ |
| `experts_per_batch`, `token_chunk` | automatic. By hand: `piece_tokens` ᴬ |
| `prefetch`, `fast_grouped_mm`, `direct_io` | automatic |
| `keep_in_ram` | `keep_ram` ᴬ, on |
| `model_path_override` | right-click, *Files from another folder* |
| `progressive_experts_dir` | `model`: the folder `lf_progressive` |
| `progressive_bpw` | `bits` in *Sampler (Advanced)* |

**Load LoRA** → *Load LoRA*

| There | Here |
|---|---|
| `lora`, `strength` | `lora_name`, `strength_model` |
| `skip_layers` auto | `0-1,38-39`. Our `auto` leaves out 0 and 1 |
| `skip_layers` none | empty |
| `lora_path_override` | right-click, *Files from another folder* |
| `first_step`, `last_step` | the same. To the end: 10000 instead of 0 |

**Text Encode** → *Text Encode*. The tokenizer is built in. An encoder from ComfyUI's *Load CLIP* goes into `clip`.

**Prompt Formatter** → *Prompt*

| There | Here |
|---|---|
| `prompt` with JSON, `render_json_to_markdown` | `from_assistant` |
| `convert_at_tags` | *Text Encode* does it |
| `visual_and_subject` | `scene`, `style` |
| `action_and_camera` | `what_happens`, `camera` |
| `audio_and_dialogue` | `speech`, `sounds`, `music` |
| `constraints` | write it into `scene` |

**Prompt Batch** → *Text Encode (Several Prompts)*: paste your list, and it is split into boxes. `cond_append` → *Join Texts*.

**Reference Media** → *References*

| There | Here |
|---|---|
| `image` to `image_4`, `video`, `audio` | `ref_1`, `ref_2` … One input for each, a new one appears by itself |
| `prev_refs` | `references` |
| `include_video_audio` | `video_sound` ᴬ |
| `image_path`, `video_path`, `audio_path` | `files` ᴬ, one path per line |

**Encode References** → *Encode References*. `vae` is the wire from *Load VAE*; the sound decoder is found by itself.

**Empty Latent** → *Empty Latent*: the same names. `vae_name` → the wire `vae` from *Load VAE*, needed only with a picture. `batch_size` is under *Show advanced inputs*.

**Sampler** → *Sampler*, or *Sampler (Advanced)* for the settings marked ²

| There | Here |
|---|---|
| `seed`, `steps`, `sampler_name`, `ref_latents` | the same |
| `scheduler` magi2_shifted | `simple` |
| `video_shift`, `audio_shift`, `sampler`, `sigmas` | the same ² |
| `attention_backend` | *Attention*, between *Load Model* and the sampler: `method` |
| Spark, Sol Sparse | spark, sol |
| Flash H8, SageAttention | flash (exact), sageattention 2 (8-bit) |
| Similar | nearest: [mamad 0.7](attention.md), which also averages, in another way |
| `spark_keep_percent` 30 | *Attention*: `keep` 0.3 |
| `spark_warmup` | *Attention*: `first_step`. The steps before it use full attention |
| `grow`, 2 sizes | *Small Steps*, between *Load Model* and the sampler: a third of the steps, `scale` 0.5 |
| `grow`, 3 sizes, with 8 steps | two *Small Steps* in a row: 1 step with 0.5, 6 steps with 0.75 |
| `preview_step` | a preview after every step |
| `live_metrics` | always on |
| `save_resume_checkpoint` | *Load Model*: `resume` ᴬ, on |

**Decode**, **Decode Batch** → *Decode*. All clips come out; `clip_index` 0 is `video` 1. The sound decoder is found by itself. `tile_size` ᴬ: 0 is automatic, as -1 there.

**Refiner** → *Refiner*

| There | Here |
|---|---|
| `size` Trained size, Exactly 2x | about 2.1 times, 2 times |
| `noise`, `seed`, `text` | the same |
| `one_step_lora` | the same ᴬ. auto finds it |

**Other nodes**

| There | Here |
|---|---|
| Grow: Own Sizes | *Small Steps*, with the same two values |
| Long Video | [30 seconds in one go](30-seconds.md), then [*Continue Clip*](continue.md) or [*Scenes*](scenes.md) |
| Load Saved Clip | *Load Latent*. It lists the clips in `output/magi2_saved` too |
| Hardware Advisor | [*Time Estimate*](time-estimate.md) for the time, [*Choose Quality*](text-to-video.md#fast-good-or-best) for the settings |
| Measure Speed | *Time Estimate*: *Measure this PC* |
| Apply | *Time Estimate*: *Set in the workflow* |
| EntroPack Builder | [*EntroPack Mix*](../weights.md#entropack): enter the GB, press *Download*. Experimental |
| Encode First Frame | *Empty Latent*: `first_frame` |
| Memory & Swap | *Load Model* |

### Workflows

| There | In *Templates* |
|---|---|
| `t2v_clean`, `t2v_low_vram` | `magi2_home_t2v` |
| `t2v_dmd2_6step_…` | `magi2_home_lora_8_steps` |
| `i2v_low_vram` | `magi2_home_first_frame` |
| `r2v_low_vram` | `magi2_home_references` |
| `t2v_your_sound` | `magi2_home_guide_audio` |
| `t2v_refiner` | `magi2_home_refiner` |
| `t2v_multi_prompt_batch` | `magi2_home_several_prompts` |
| `t2v_entropack_batch2` | `magi2_home_several_seeds` |
| `t2v_entropack_720p_spark` | `magi2_home_attention`, with `method` spark |

### Programs

| There | Here |
|---|---|
| `download_models.py` | the *Download* button in *Load Model*, or `download.py` |
| `--quant qtip2`, `qtip15`, `w4a8` | `--weights qtip`, `mix`, `w4a8` |
| `--dir`, `--preview`, `--dry-run` | `--folder`, `--preview`, `--dry-run` |
| `cli_test.py` | [`make_clip.py`](make-clip.md), with ComfyUI running |

### Not here

- `speed_mode` Balanced, Fast and Turbo
- `top_k`
- TurboVAED
- a clip without ComfyUI

They stay available in Alissonerdx's pack beside ours.

## Coming from darkshark's pack

Its wires don't fit ours: use the nodes of one pack in a workflow. The same seed gives another clip, because the weights differ.

### Your files

| You have | Here |
|---|---|
| MAGI-2 INT4 ConvRot | choose its folder in *Load Model*, experimental. [Our file](../weights.md) reads less per step |
| speed LoRA | *Load LoRA* lists it |
| refiner and its LoRA | *Refiner* finds them |
| `ear_vae.pyt` | *Decode* finds it |
| Qwen3.5-27B, whole or as GGUF | choose it in *Text Encode*, or connect ComfyUI's *Load CLIP* to its `clip`, experimental. Or press *Download* in *Load Model* for ours, 18.3 GB |
| `Wan2.2_VAE.pth` in `models/magi2` | right-click *Load VAE*, *Files from another folder* |

### Its nodes

| There | Here |
|---|---|
| Max RAM | *Load Model*: `ram_gb`. 0: automatic. It counts the weights, Max RAM counts everything |
| Keep between clips | *Load Model*: `keep_ram` ᴬ, on |
| Block Swap, Fast Memory | automatic. By hand in *Load Model*: `card_gb` ᴬ, `trunk_layers` ᴬ, `piece_tokens` ᴬ, `read_ahead` ᴬ |
| Load Model, Load LoRA, Text Encode, Encode References | the same names |
| Encode First Frame | *Empty Latent*: `first_frame` |
| Reference Image, Video, Audio | *Reference* |
| References | *References*. Every input takes a picture, a video or a sound, and the prompt uses its name: `ref_1`, `ref_2` |
| Sampler: size, seconds, fps | *Empty Latent* |
| Sampler: steps, seed | *Sampler* |
| Sampler: `small_start` | [*Small Steps*](small-steps.md) |
| Decode Video and Audio | *Decode*. The tiles are automatic. By hand: `tile_size` ᴬ |
| Clip Size, Upscale Text, Upscale Input, Upscale | [*Refiner*](refiner.md), between *Sampler* and *Decode* |
| Upscale On/Off | *Refiner*: `refine` |

### Its values

| There | Here |
|---|---|
| LoRA strength 1, 8 steps | strength 0.8 from step 5 on: [8 steps](lora-8-steps.md) |
| 640×352 with the upscale | 896×512 at 12.5 fps, then *Refiner* |
| without the upscale: 25 fps | *Empty Latent*: `fps` 25 |

## Mix the nodes

For Alissonerdx's pack and [ComfyUI-MAGI2Wrapper](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper) by mesmerlord.

**In *Templates*:** *MAGI-2 With the nodes by Alissonerdx*, or the file `magi2_home_with_magi2_comfyui.json`. Prompt and reference go through Alissonerdx's nodes, the clip is made by our sampler.

| From the other packs | Into our nodes |
|---|---|
| encoded text | `positive` of our samplers |
| references | `references` of *Text Encode* and *Encode References* |
| encoded references | `ref_latents` of our samplers |
| encoded first picture | `first_frame` of *Empty Latent* |
| `samples` | *Decode* |

| From our nodes | Into the other packs |
|---|---|
| encoded text | their samplers |
| `samples` | their decoders, and the *Refiner* of MAGI-2-ComfyUI |

The `model` wires do not fit: use the *Load Model* of the pack whose sampler you use.

## Problems

- **Red nodes when the workflow opens.** MAGI-2-ComfyUI is not installed.
- **"The text was encoded with references, but this sampler gets none."** Connect the encoded references to `ref_latents`.
- **A file is missing in *Load Model*.** Press `R` in ComfyUI. If it lies in another folder, right-click the node and choose *Files from another folder*.
