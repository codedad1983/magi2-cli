# Every setting

The defaults work as they are. ComfyUI shows the same texts beside each node: select it and press *i*. Times are for 5 seconds at 896×512, unless noted. ᴬ marks settings that are folded away: *More settings* on the node shows them (in Nodes 2.0: *Show advanced inputs*). One that you changed stays visible.

**Which setting changes what**

| I want | Setting | Price |
|---|---|---|
| more precise experts | `quality` at *best*, or `bits` | more GB read per step |
| faster steps | `ram_gb` higher | RAM |
| less RAM used | `ram_gb` lower | slower steps with a slow SSD |
| the RAM back after a clip | ComfyUI's *Unload Models*, or `keep_ram` off | the next clip starts later |
| less card memory used | `keep_free_gb` higher, smaller `width`, `height` or `seconds` | fewer experts or layers on the card |
| a longer or larger clip | nothing: [the nodes plan the memory](../your-pc.md#how-the-nodes-use-your-memory) | time |
| cheaper attention | [*Attention*](../workflows/attention.md) | small changes in the picture |
| a faster large clip | [*Small Steps*](../workflows/30-seconds.md) | a little softer |
| a clip in fewer steps | *Load LoRA*, `steps` at 8 | quality: see [the page](../workflows/lora-8-steps.md) |
| a sharper preview, or none | [see here](../workflows/text-to-video.md#the-preview) | — |
| faster references | `image_scale` at 0.5: [times](../workflows/references.md#time); `video_scale` at 0.5 | detail |

## MAGI-2 Home Load Model

Chooses the weights and how much RAM and card memory they may use. Auto fits your card, RAM and SSD.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `model` | auto | auto, installed files | The weights. auto: our file if you have it, otherwise the smallest one from Alissonerdx, because it is read fastest. Unfinished downloads are left out, and the log names the file. With other files than ours, leave `trunk` on auto; `quality`, `bits` and `min_bits` change nothing, because their bits are fixed. [Which weights?](../weights.md) |
| `ram_gb` | 0 | 0 to 10000 | GB of RAM for the experts, kept for the next clip. 0: what is free, minus a tenth (at least 6 GB) and room for the pictures, up to what the clip can use: about 105 to 120 GB with the defaults, up to about 260 GB with `min_bits` 4. A number you enter is not limited, except by the free RAM. If ComfyUI closes while it loads, enter fewer GB here |
| `trunk` ᴬ | auto | auto | The 4% of the model outside the experts. auto: from the model file |
| `trunk_layers` ᴬ | -1 | -1 to 40 | How many of these 40 layers stay on the card; the others wait in RAM. -1: as many as fit. Fewer: room for larger clips, but slower steps |
| `card_gb` ᴬ | -1 | -1 to 10000, steps of 0.5 | GB of the card for experts. -1: what is left beside the layers and a margin. Too high: the clip stops with an error |
| `ssd_gb_s` ᴬ | 0 | 0 to 100, steps of 0.1 | The SSD's speed, for planning. 0: measured for 1.5 s, once, and remembered in `user/magi2_home/ssd.json`. If a clip shows another speed, the next one measures again |
| `read_ahead` ᴬ | auto | auto, on, off | Reads the first step while the prompt is encoded. auto: only if the RAM is enough for both. on with too little RAM: slower |
| `retries` ᴬ | 3 | 0 to 100 | New tries if the card's memory runs out, each with 2.5 GB less for experts. Finished steps are kept, and the clip stays the same. If that isn't enough, the clip goes on in pieces, unless *Attention* is on |
| `unload_models` ᴬ | on | on, off | Moves ComfyUI's other models off the card before sampling. They load again later |
| `self_test` ᴬ | on | on, off | Tests the card's arithmetic before the first clip, and after a new driver, card, PyTorch or version of these nodes. Once |
| `keep_timings` ᴬ | on | on, off | Adds size, settings and times of each clip to `user/magi2_home/runs.jsonl`, for *Time Estimate*. No prompts, no file names. The file stays on your PC |
| `keep_free_gb` ᴬ | 1 | 0 to 10000, steps of 0.25 | GB of the card that stay free for the screen and other programs. If they take more during a clip, raise it |
| `piece_tokens` ᴬ | 0 | -1 to 10,000,000 | How many tokens of a clip the card computes at once. 0: the whole clip if it fits, otherwise pieces. -1: always the whole clip. Smaller pieces need less card memory and take longer; the clip stays the same. 5 s at 896×512 has about 30,000 tokens |
| `waiting_tokens` ᴬ | -1 | -1 to 10,000,000 | How many tokens wait in RAM meanwhile, 49 KB each. More frees more of the card and takes longer. -1: as many as needed. Only with `piece_tokens` above 0 |
| `trunk_from_ssd` ᴬ | auto | auto, off | Reads the layers of the trunk that fit neither on the card nor in RAM from the SSD in every step. That takes longer; the clip stays the same |
| `keep_ram` ᴬ | on | on, off | Keeps the RAM for the next clip, which then starts sooner. Off: other programs get it back after every clip. ComfyUI's *Unload Models* gives it back too |
| `resume` ᴬ | on | on, off | After a cancel, a crash or a restart, the next *Run* with the same settings and seed goes on after the last finished step. The step is kept in `user/magi2_home/resume` until the clip is done, at most a week |
| `min_bits` ᴬ | auto | auto, 1, 2, 4 | The fewest bits an expert may get: 1, 2 or 4. auto: 2 in steps with a LoRA if the clip has fewer than 10, otherwise 1. If you type `bits` in the sampler, such as `1.58*8`, auto leaves them as they are. 2 or 4 also raises typed bits |

Only *MAGI-2 Home* samplers and *for KSampler* accept this `model`.

## MAGI-2 Home Load LoRA

Between *Load Model* and the sampler. Several in a row are combined. The LoRA works beside the weights; nothing is converted.

For 8 steps instead of 16, see [8 steps with a LoRA](../workflows/lora-8-steps.md).

| Setting | Default | Range | What it does |
|---|---|---|---|
| `lora_name` | — | installed files | A file from `models/loras` or `models/magi2/loras`. It costs less than 0.5 s per step |
| `strength_model` | 1 | -100 to 100 | How strongly it works. 0 switches it off, unless `sound_strength` is a number |
| `skip_layers` ᴬ | empty | text | Layers of the model, 0 to 39, that this LoRA leaves unchanged, such as `0,1,38,39` or `0-1,38-39`. `38:0.5` gives layer 38 half of the strength. `auto` leaves out the layers known to do harm: 0 and 1 in Alissonerdx's DMD2 v3 and v4, none in other files. The report names them |
| `first_step` ᴬ | 1 | 1 to 10000 | The LoRA works from this step on. The steps before it run without it and are as long as in a clip of 16 steps. Only the scheduler *simple* changes the length of the steps |
| `last_step` ᴬ | 10000 | 1 to 10000 | The LoRA works up to this step. 10000: to the end |
| `sound_strength` ᴬ | same | same, or -100 to 100 | How strongly the LoRA changes the sound: voices, noises, music. same: as `strength_model`. Sound good, picture too harsh: lower `strength_model` and write the old number here. With `strength_model` 0, only the sound changes. Experts always use `strength_model` |
| `model` | — | wire | From *Load Model* or another *Load LoRA* |

## MAGI-2 Home Load LoRA (KSampler)

The same as [MAGI-2 Home Load LoRA](#magi-2-home-load-lora). This node is for the `MODEL` of *MAGI-2 Home for KSampler*.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `lora_name` | — | installed files | A file from `models/loras` or `models/magi2/loras` |
| `strength_model` | 1 | -100 to 100 | How strongly it works. 0 switches it off, unless `sound_strength` is a number |
| `skip_layers` ᴬ | empty | text | Layers of the model, 0 to 39, that this LoRA leaves unchanged, such as `0,1`. `38:0.5`: half of the strength. `auto`: without the layers known to do harm |
| `first_step` ᴬ | 1 | 1 to 10000 | The LoRA works from this step on. ComfyUI's scheduler sets the length of the steps |
| `last_step` ᴬ | 10000 | 1 to 10000 | The LoRA works up to this step. 10000: to the end |
| `sound_strength` ᴬ | same | same, or -100 to 100 | How strongly the LoRA changes the sound. same: as `strength_model` |
| `model` | — | wire | From *for KSampler* or another node of this kind |

## MAGI-2 Home Choose Quality

Fast, Good or Best, with the time that your clip takes on this PC. Put it between *Load Model* and the sampler, and connect both `model` and `steps`.

| `quality` | Steps | LoRA | Size of the steps |
|---|---|---|---|
| Fast | 8 | yes | the first 6 at three quarters of the width and height |
| Good | 8 | yes | full |
| Best | 16 | no | full |

Fast is a little softer. It saves time with large clips and slower cards, and none if the PC mostly waits for the SSD: the node says so. If the LoRA is missing, press *Download* in *Load Model*.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `quality` | Good | Fast, Good, Best | The choice. Size and length stay yours, in *Empty Latent* |
| `steps` ᴬ | 0 | 0 to 10,000 | 0 takes the number from the table |
| `small_steps` ᴬ | -1 | -1 to 10,000 | How many steps, from the first on, are smaller. -1: as in the table |
| `lora_name` ᴬ | magi2_dmd2_v3_4-6step_WIP_g0042.safetensors | a list | The LoRA for Fast and Good. Best uses none |
| `strength_model` ᴬ | 0.8 | -100 to 100 | How strongly it works |
| `skip_layers` ᴬ | 0,1 | text | Layers, 0 to 39, that the LoRA leaves unchanged |
| `first_step` ᴬ | 5 | 1 to 10,000 | The LoRA works from this step on. The steps before decide the scene without it |
| `model` | — | wire | From *Load Model*, *Load LoRA* or *Attention* |
| `vae` | — | wire | The Wan 2.2 VAE. Fast needs it to enlarge the clip after the smaller steps. Without it, all steps have the full size |

## MAGI-2 Home Text Encode

Encodes the prompt with Qwen3.5-27B: 5 to 35 s, 1 GB of card memory. An unchanged prompt is not encoded again, also after a restart.

Describe what happens, one thing after the other, what the camera does and what one hears. Put speech in quotation marks.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `text_encoder` | — | installed files | The Qwen3.5-27B file |
| `prompt` | — | text | The clip. `{a\|b}` picks one at random |
| `keep` ᴬ | on | on, off | Keeps the encoded prompt in `magi2_home/texts` in ComfyUI's user folder, at most 300 MB in all. Your words are not stored, only the numbers made from them |
| `references` | — | wire | The pictures, videos and sounds that the prompt calls `ref_1`, `ref_2` or `@Image1`, `@Video1`, `@Audio1` |

The prompt is placed inside the fixed Chinese text of Sand.ai's code. `text` also fits ComfyUI's own samplers. The encoded text of [MAGI-2-ComfyUI](https://github.com/alisson-anjos/MAGI-2-ComfyUI) and [ComfyUI-MAGI2Wrapper](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper) fits our samplers.

## MAGI-2 Home Prompt

Writes the prompt from single fields, in the order that suits MAGI-2. Empty fields are left out. *Examples* fills in one of twelve scenes for you to change. Connect `prompt` to *Text Encode*. [Write a prompt](../prompts.md)

| Setting | Default | Range | What it does |
|---|---|---|---|
| `scene` | empty | text | The place, the light, and who is there: age, hair, clothes |
| `what_happens` | empty | text | One thing after the other. For several scenes, start each on a new line: `Shot 1. …` |
| `camera` | empty | text | "stays still", "follows her from behind" |
| `speech` | empty | text | One line per speaker: `The woman (whispering): They are hard to spot.` |
| `sounds` | empty | text | What one hears besides the voices |
| `music` | none | none, quiet, described in sounds | none writes "No music.", quiet "Quiet music in the background." |
| `style` | empty | text | "realistic", "hand-drawn cartoon" |
| `shot` | as written | a menu | How close the camera is, and from where it looks. *as written*, here and below: adds nothing |
| `camera_moves` | as written | a menu | Stays still, comes closer, follows, circles … |
| `light` | as written | a menu | Daylight, window, evening sun, neon … |
| `look` | as written | a menu | Natural, cinema, phone video, cartoon, clay figures … |
| `sound` | as written | a menu | What one hears in the background, or music. With music here, `music` no longer writes "No music." |
| `from_assistant` | empty | text | A finished prompt from an AI assistant, or the JSON of Sand.ai's prompt helper. Used instead of all other fields |
| `layout` ᴬ | sentences | sentences, headings | headings: the fields under the headings of Sand.ai's prompt helper |

## MAGI-2 Home Idea

Writes a long, exact prompt from one sentence, on your PC. Nothing has to be downloaded: Qwen3.5-27B, which reads the prompts of MAGI-2, writes it too.

Connect the output to `prompt` of *Text Encode*. Press *Write the prompt*, or Run for prompt and clip together.

The prompt appears in the node, and you can change it. Your text stays when you change a setting. A new idea or the button writes a new one. Empty the box and run it to get the written one back.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `idea` | empty | text | One sentence, in any language. What you name is kept: people, words they say, camera, music, several scenes |
| `seconds` | 5 | 0.1 to 3600, steps of 0.5 | The length of the clip, as in *Empty Latent*. In a film, the length of each scene |
| `scenes` | 1 | 1 to 100 | More than 1 writes a film of so many scenes, for `scenes` of *Scenes*. Each scene goes on where the last one ends, or begins a new shot with `cut: yes` |
| `seed` | 0 | 0 to 2⁶⁴ − 1 | Another number gives another prompt. The same idea, seed and settings give the same one, and the clip isn't made again |
| `prompt` | empty | text | What you change here stays when you change a setting. A new idea or the button below writes a new one. An empty box gets the written prompt back |
| `picture_is` | first picture | first picture, ref_1, only for the idea | `first picture`: the clip begins with it. `ref_1`: a reference. `only for the idea`: MAGI-2 doesn't get it, so the prompt describes it. Connect the picture to MAGI-2 too, except for the last |
| `writer` ᴬ | auto | auto, Ollama or LM Studio | auto takes Qwen3.5-27B on a card with 24 GB or more. On a smaller card, it takes the largest Qwen3.5 or Gemma 4 in `models/text_encoders` that fits. If there is none, press *Download* in the node: Qwen3.5-9B, 7.3 GB |
| `temperature` ᴬ | 0.7 | 0 to 2, steps of 0.05 | Lower stays closer to your sentence, higher adds more of its own |
| `max_tokens` ᴬ | 2048 | 64 to 32,768 | The longest prompt that it may write. A film gets at least 512 for each scene |
| `address` ᴬ | empty | text | For Ollama or LM Studio. Empty: this PC, with the usual port. Or another PC in your network: its address, a colon and the port (11434 for Ollama, 1234 for LM Studio) |
| `model_name` ᴬ | empty | text | For Ollama or LM Studio, such as qwen3.5:9b. Empty: the model listed at the top there |
| `picture` | — | wire | The writer looks at it |

## MAGI-2 Home Text Encode (Several Prompts)

One box per clip. The clips are computed together and share the reading from the SSD.

Every prompt gets its clip, also if `batch_size` in *Empty Latent* is 1.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `text_encoder` | — | installed files | The Qwen3.5-27B file |
| `prompts` | — | 2 to 32 | How many boxes there are |
| `prompt_1`, `prompt_2` … | — | text | What happens in clip 1, clip 2 and so on. A text from another node can be connected |
| `references` | — | wire | The same for all clips, see *Reference* |

For one prompt with several seeds, use *Text Encode* and set `batch_size` in *Empty Latent*.

## MAGI-2 Home Join Texts

Joins the prompts of several *Text Encode* nodes, so that one sampler computes their clips together.

Every prompt gets its clip, also if `batch_size` in *Empty Latent* is 1.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `text_1`, `text_2` … | — | wire | One encoded prompt each. A new slot appears when the last one is connected, up to 100 |

## MAGI-2 Home References

What the clip should follow: persons, objects, places, styles, movements, voices. Experimental. One picture, video or sound per input. In the prompt, use the names of the inputs, and say what to keep. Connect the output to *Text Encode* and to *Encode References*.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `ref_1`, `ref_2` … | — | wire | A picture, a video or a sound. A new input appears when the last one is connected, up to 100 |
| `take` | as written | as written, choose | *choose*: a menu for each of the first nine references: camera, cuts and movement; camera and cuts; movement; person; clothes; thing; place; look; voice. Each choice puts a line in front of every prompt |
| `video_sound` ᴬ | on | on, off | Also uses the sound inside the videos |
| `too_long` ᴬ | whole | whole, cut | For a video or sound of more than 30 s. whole: all of it is used. cut: only its first 30 s |
| `several_pictures` ᴬ | one video | one video, one reference each | When one input brings several pictures. one video: they are its frames. one reference each: the names after them move on, and the report shows the new ones |
| `fps` ᴬ | 12.5 | 0.01 to 1000 | Frames per second of a video that comes as pictures |
| `detail` | all | all, leave out what looks alike | *leave out what looks alike*: smooth areas, black borders and what a video repeats are not computed, so steps are shorter. For the pictures and videos of this node |
| `leave_out` ᴬ | 0.5 | 0 to 0.95, steps of 0.05 | The most that `detail` leaves out, as a share of each picture and video. The larger number counts, here or in *Encode References* |
| `references` | — | wire | More references, from *Reference* or another pack. They count on after the ones here |

## MAGI-2 Home Reference

One reference per node. For most clips, [*References*](#magi-2-home-references) is simpler; this one can give a video another sound. Experimental.

One node behind the other gives `ref_1`, `ref_2` and so on. Connect the last one to *Text Encode* and to *Encode References*, use the names in the prompt, and say what to keep from each picture.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `references` | — | wire | The references before this one |
| `image` | — | wire | A picture; each one of a batch is its own reference. About 4,100 tokens, a seventh of a 5 s clip at 896×512 |
| `video` | — | wire | A video, best from 2 to 30 s long. 5 s at full size: as many tokens as the clip itself |
| `audio` | — | wire | A sound, best from 2 to 30 s long. Beside a video, it replaces the video's own |
| `fps` | 12.5 | 0.01 to 1000 | Frames per second of a video that comes as single frames |
| `video_sound` | on | on, off | Also uses the sound inside the video |
| `too_long` | stop | stop, cut | For a video or sound of more than 30 s. stop: it is used whole, and a notice says so. cut: only its first 30 s are used |

The reference nodes of MAGI-2-ComfyUI and ComfyUI-MAGI2Wrapper fit our nodes too.

## MAGI-2 Home Encode References

Prepares the references for the sampler. `ref_latents` fits all our samplers and *for KSampler*.

For reference videos, set `video_scale` to 0.5, as in the workflow: a quarter of the computing.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `video_scale` | 1 | 0.01 to 100, steps of 0.05 | The size of reference videos. 1: at most 896×512 pixels in area. 0.5: a quarter of the tokens, less detail. Above 1: larger |
| `image_scale` | 1 | 0.01 to 100, steps of 0.05 | The size of reference pictures. 1: about 1 megapixel. 0.5: a quarter of the tokens, less detail. Above 1: larger |
| `longest_side` ᴬ | 0 | 0 to 16384, steps of 16 | The most pixels on the long side. 0: no limit |
| `video_fps` ᴬ | 12.5 | 0.01 to 1000, steps of 0.5 | Frames taken from each second of a video. Other values only with our samplers. Fewer: faster, but quick movements get lost |
| `image_fit` ᴬ | pad | pad, crop, stretch | How a picture gets one of the model's 14 shapes. pad: black around it, as in Sand.ai's code |
| `loudest` ᴬ | -31 | -200 to 0 | Louder reference sounds are turned down to this mean, in dB. 0: never. -31 is Sand.ai's value |
| `detail` | all | all, leave out what looks alike | *leave out what looks alike*: smooth areas, black borders and what a video repeats are not computed, so steps are shorter. The clip and all sounds keep every token |
| `leave_out` ᴬ | 0.5 | 0 to 0.95, steps of 0.05 | The most that `detail` leaves out, as a share of each picture and video. Where less looks alike, less goes |
| `references`, `vae` | — | wire | From *References*; the Wan 2.2 VAE |

## MAGI-2 Home Empty Latent

Size, length and number of clips. The latent holds video and sound and fits our samplers and ComfyUI's own.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `shape` | 16:9 | 16:9, 9:16 (phone), 1:1, 7:5, 4:3, 3:4, 21:9, as first_frame, custom | Fills in `width` and `height`. *as first_frame*: the shape of the picture connected there |
| `size` | medium | small, medium, 720p, 1080p, custom | Fills in `width` and `height`. Larger shows more detail and takes longer |
| `width`, `height` | 896, 512 | 16 to 16384, steps of 16 | The size in numbers. *Time Estimate* shows what a size costs |
| `seconds` | 5 | 0 to 3600, steps of 0.1 | The length, rounded up to the next one possible. 0: one still picture, without sound |
| `frames` ᴬ | 0 | 0 to 100,000 | Exactly this many frames instead of `seconds`. 0: `seconds` counts. 1: one still picture. *Decode* cuts to this number, ComfyUI's *VAE Decode* does not. With `first_frame` and `last_frame`, the clip can end up to three frames before the last one |
| `fps` | 12.5 | 0.01 to 1000 | Frames per second. The model was made for 12.5 and 25. More take longer |
| `batch_size` ᴬ | 1 | 1 to 4096 | Several clips: one prompt with `seed`, `seed` + 1 and so on, or one prompt per clip. With euler and cfg 1 they share the reading from the SSD; with other samplers or cfg above 1 they are computed one after the other. Each further clip takes 2.84 GB of card memory. What doesn't fit runs in the next round. All clips get the same picture and sound |
| `first_frame` | — | wire | The clip starts with this picture. The contrast can come out harder than from text alone, and in a crowd, a similar person can appear twice |
| `last_frame` | — | wire | The clip ends just before this picture, so another clip can start from it. Experimental: the model was not made for it. It works better together with `first_frame` |
| `frame_fit` ᴬ | crop | crop, pad, stretch | A picture of another shape: crop, pad or stretch |
| `guide_audio` | — | wire | This is the clip's sound, and the model makes a video with it. If it is shorter than the clip, the model goes on from there. For a voice to imitate, use *Reference* |
| `vae` | — | wire | The Wan 2.2 VAE, needed for the pictures |

Clips that are computed together are as good as alone, but not the same: they share the choice of the experts that get more bits. Clips that don't fit on the card together are computed one after the other and are the same as alone.

To change an earlier clip, connect its latent to the sampler and lower `denoise`.

## MAGI-2 Home Continue Clip

Continues a clip with its movement, light and voice. Takes the place of *Empty Latent*. *Decode* gives the old and the new part as one clip. [Continue a clip](../workflows/continue.md)

| Setting | Default | Range | What it does |
|---|---|---|---|
| `video` | — | wire | The clip to continue: from *Load Video*, or the frames from *Decode* |
| `vae` | — | wire | The Wan 2.2 VAE |
| `seconds` | 5 | 0.1 to 3600, steps of 0.1 | How much to add |
| `seen_seconds` ᴬ | 0 | 0 to 3600, steps of 0.1 | How much of the clip's end the model sees at full size. 0: only the last picture. More takes longer and lets contrast rise in the new part |
| `width`, `height` ᴬ | 0, 0 | 0 to 16384, steps of 16 | 0: as the clip, at most 1280×720 in area. The old part gets this size too |
| `model_fps` ᴬ | 0 | 0 to 1000 | Frames per second that the model makes. 0: 12.5 or 25, whichever is nearer to the clip's own. The finished clip keeps its own |
| `frame_fit` ᴬ | crop | crop, pad, stretch | If the new size has another shape |
| `batch_size` ᴬ | 1 | 1 to 4096 | Several continuations to choose from |
| `match_colors` ᴬ | on | on, off | Gives the new part the brightness, contrast and colours of the old one, so that nothing jumps where they meet |
| `memory_seconds` ᴬ | 5 | 0 to 3600, steps of 0.5 | How much of the clip the model sees at a smaller size, picture and sound: so movement, voice, light and sharpness go on. More takes longer |
| `memory_scale` ᴬ | 0.5 | 0.05 to 1, steps of 0.05 | The size at which it sees them |
| `audio` | — | wire | The sound of a clip that comes as frames. Beside a video, it replaces the video's own |
| `fps` ᴬ | 12.5 | 1 to 240 | Only for a clip that comes as frames |
| `memory_noise` ᴬ | 0.08 | 0 to 1, steps of 0.01 | A little noise on what the model sees of the old clip, so that brightness and contrast don't climb in the new part. 0: none. Needs `memory_seconds` |
| `memory_until` ᴬ | 0.5 | 0 to 1, steps of 0.05 | The part of the steps in which the model sees the clip at the smaller size. 0.5: the first half, which decides movement and light. In all steps (1) it copies texture from the small pictures, and patterns appear |
| `match_detail` ᴬ | 1 | 0 to 1, steps of 0.05 | Keeps the fine detail of the new part as strong as in the old one, so that no pattern appears where they meet. 0: off |

## MAGI-2 Home Change Seconds

Makes a few seconds of a finished clip again. Everything before and after them stays as it is, picture and sound. Takes the place of *Empty Latent*. *Decode* gives the whole clip with the new part in it.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `from` | 2 | 0 to 36,000, steps of 0.1 | The seconds between which the clip changes. `to` at 0: up to the end. The model makes four frames at a time, so the new part can end up to three frames later; the report says when |
| `to` | 3.5 | 0 to 36,000, steps of 0.1 | The seconds between which the clip changes. `to` at 0: up to the end. The model makes four frames at a time, so the new part can end up to three frames later; the report says when |
| `change` | picture and sound | picture and sound, picture, sound | What is made again: both, the picture, or the sound. The other one stays |
| `seen_seconds` ᴬ | 3 | 0 to 3600, steps of 0.5 | How much of the clip the model sees before and after the new part. More takes longer |
| `width` ᴬ | 0 | 0 to 16,384, steps of 16 | The size at which the new part is made. 0: as the clip, at most 1280×720 in area. The finished clip keeps its own |
| `height` ᴬ | 0 | 0 to 16,384, steps of 16 | The size at which the new part is made. 0: as the clip, at most 1280×720 in area. The finished clip keeps its own |
| `model_fps` ᴬ | 0 | 0 to 1000, steps of 0.5 | Frames per second that the model makes. 0: as the clip, or half of it above 32. The finished clip keeps its own |
| `batch_size` ᴬ | 1 | 1 to 4096 | Several versions to choose from |
| `match_colors` ᴬ | on | on, off | Gives the new part the brightness, contrast and colours of the clip around it |
| `fps` ᴬ | 12.5 | 1 to 240 | Only for a clip that comes as frames |
| `video` | — | wire | The clip: from *Load Video*, or the frames from *Decode* |
| `vae` | — | wire | The Wan 2.2 VAE |
| `audio` | — | wire | The sound of a clip that comes as frames. Beside a video, it replaces the video's own |

## MAGI-2 Home Improve Clip

Gives a finished clip cleaner detail, also one from another model, and enlarges it if you like. Or changes only a painted area. Connect `latent` to *Sampler*, and describe the clip in the prompt as it should be.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `strength` | 0.35 | 0.01 to 1, steps of 0.05 | How much is made again. Less stays closer to the clip, more repairs more. For something new in an area: 0.7 to 1 |
| `size` | as it is | as it is, 896 x 512, 1280 x 720, 1920 x 1088 | A larger size gives more detail and takes longer. Other shapes than 16:9 keep theirs and get the same number of pixels |
| `sound` | keep | keep, new | keep gives the clip's own sound back unchanged; a silent clip stays silent. new makes one from the prompt |
| `soft_edge` ᴬ | 32 | 0 to 1024, steps of 2 | Pixels around the area in which new and old blend |
| `width` ᴬ | 0 | 0 to 16,384, steps of 16 | Your own size instead of `size` |
| `height` ᴬ | 0 | 0 to 16,384, steps of 16 | Your own size instead of `size` |
| `batch_size` ᴬ | 1 | 1 to 4096 | Several versions to choose from |
| `fps` ᴬ | 12.5 | 0.01 to 1000 | For a clip that comes as frames |
| `video` | — | wire | The clip, from *Load Video* or *Decode* |
| `vae` | — | wire | The Wan 2.2 VAE |
| `area` | — | wire | Only this area is made again, everything else stays as it is. One mask for the whole clip, or one for each frame |
| `audio` | — | wire | For a clip that comes as frames |

## MAGI-2 Home Bridge

Makes the seconds between two clips, with the movement, light and sound of both. Without `next_video`, the clip becomes a loop. Takes the place of *Empty Latent*; *Decode* gives the finished clip.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `seconds` | 3 | 0.1 to 3600, steps of 0.1 | How long the new part is |
| `result` | both clips and the new part | both clips and the new part, only the new part | Both clips and the new part, or only the new part. A loop is the clip and the new part |
| `next_seconds` ᴬ | 1 | 0.1 to 3600, steps of 0.1 | How much of the next clip's start the model sees, picture and sound: so the new part ends in its movement |
| `memory_seconds` ᴬ | 5 | 0 to 3600, steps of 0.5 | How much of the first clip's end the model sees at a smaller size, picture and sound |
| `memory_scale` ᴬ | 0.5 | 0.05 to 1, steps of 0.05 | The size at which it sees that |
| `memory_noise` ᴬ | 0 | 0 to 1 | A little noise on what the model sees of both clips |
| `match_colors` ᴬ | on | on, off | The new part begins with the brightness, contrast and colours of the first clip and ends with those of the next |
| `width` ᴬ | 0 | 0 to 16,384, steps of 16 | 0: as the first clip, at most 1280×720 in area. Both clips get this size |
| `height` ᴬ | 0 | 0 to 16,384, steps of 16 | 0: as the first clip, at most 1280×720 in area. Both clips get this size |
| `frame_fit` ᴬ | crop | crop, pad, stretch | If a clip has another shape: crop, pad or stretch |
| `model_fps` ᴬ | 0 | 0 to 1000, steps of 0.5 | Frames per second that the model makes. 0: 12.5 or 25, whichever is nearer to the first clip's own. The finished clip keeps the first clip's own |
| `fps` ᴬ | 12.5 | 1 to 240 | For clips that come as frames |
| `next_fps` ᴬ | 12.5 | 1 to 240 | For clips that come as frames |
| `batch_size` ᴬ | 1 | 1 to 4096 | Several new parts to choose from |
| `video` | — | wire | The clip before, from *Load Video*, or the frames from *Decode* |
| `vae` | — | wire | The Wan 2.2 VAE |
| `next_video` | — | wire | The clip after. Empty: the new part leads back to the start of the first clip, a loop |
| `audio` | — | wire | The sound of a clip that comes as frames. Beside a video, it replaces the video's own |
| `next_audio` | — | wire | The sound of a clip that comes as frames. Beside a video, it replaces the video's own |

## MAGI-2 Home New Sound

Makes new speech and noises for a finished video. The model sees a small copy of the pictures; the old sound is not used. Connect `audio` to *Create Video*, with the video's own pictures and frame rate, or to *Preview Audio*.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `seed` | 42 | 0 to 2⁶⁴ − 1 | Another number gives another sound |
| `steps` | 16 | 1 to 10,000 | More take longer |
| `fps` | 12.5 | 0.01 to 1000 | Only for a video that comes as pictures. Connect `fps` of *Decode* |
| `longest_side` ᴬ | 448 | 16 to 16,384, steps of 16 | Size of the pictures that the model sees. Lower needs less memory |
| `model_fps` ᴬ | 12.5 | 12.5, 25 | How many pictures per second it sees. 25 is for fast action and takes longer |
| `quality` ᴬ | balanced | fast, balanced, best | As in *Sampler* |
| `model` | — | wire | From *Load Model*, also through *Load LoRA* |
| `positive` | — | wire | From *Text Encode*: what one sees and hears, spoken words in quotation marks. Several prompts give one track each |
| `vae` | — | wire | `wan2.2_vae.safetensors`, for reading the pictures |
| `video` | — | wire | From *Load Video*, or `images` from *Decode* |
| `ref_latents` | — | wire | From *Encode References*, for a voice of your choice |

## MAGI-2 Home Scenes

Several scenes, one after the other. Each goes on where the last one ends. [Several scenes](../workflows/scenes.md)

| Setting | Default | Range | What it does |
|---|---|---|---|
| `scenes` | — | text | One box for each scene. *As one text*: all in one box, with a line `---` between two. [Settings for one scene](../workflows/scenes.md#for-one-scene) |
| `name` | scenes | text | The folder in `output/magi2_scenes`. Another name begins a new clip |
| `run` | next scene | next scene, scene again, all scenes | The first one that is missing or outdated; another take with another seed, then *next scene* again; all that are missing, without stopping |
| `scene` | 0 | 0 to 10000 | Which one *scene again* makes. 0: the last one |
| `width`, `height` | 896, 512 | 16 to 16384, steps of 16 | The size of all scenes |
| `seconds` | 5 | 0.1 to 3600, steps of 0.1 | The length of a scene that has none of its own |
| `vae` | — | wire | The Wan 2.2 VAE |
| `first_frame` | — | wire | The first scene starts with this picture |
| `together` | 0 | 0 to 3600 | 10: scenes of up to 10 s in all are made in one Run, without a join, as far as it fits your PC. Another number is used as you type it. *scene again* makes all of them again. Finished scenes stay as they are. 0: every scene by itself |
| `every_scene` ᴬ | — | text | Stands before the text of every scene |
| `first_seed` ᴬ | 42 | 0 to 2⁶⁴ − 1 | The second scene gets the next one, and so on |
| `fps` ᴬ | 12.5 | 0.01 to 1000 | Frames per second |
| `memory_seconds`, `memory_scale`, `seen_seconds`, `memory_noise`, `memory_until`, `match_detail` ᴬ | 5, 0.5, 0, 0.08, 0.5, 1 | | As in [*Continue Clip*](#magi-2-home-continue-clip) |

## MAGI-2 Home Save Scene

Keeps the scene and shows the clip with all scenes so far. `scene` comes from *Scenes*, `images` and `audio` from *Decode*. `samples` from the sampler keeps the latents of every take.

## MAGI-2 Home Time Estimate

Shows how long a clip will take on your PC, before you press Run.

Press *Measure this PC* once: it takes about 10 s, the first time longer. Before that, the estimate is a rough guess.

Put the node in front of the sampler: model, prompt and latent go through it unchanged. Without wires, it finds the sampler in the workflow by itself.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `model`, `positive`, `latent_image` | — | wire | It reads the settings from them |
| the values in the node | — | — | They show what another size, length, number of clips, bits, RAM, SSD or card would change. The workflow stays as it is until you press *Set in the workflow* |

It also gives the estimate as `text` and as `seconds_per_clip`.

## MAGI-2 Home Sampler

Makes the clip. It works like ComfyUI's *KSampler*, without `cfg` and without a negative prompt, which MAGI-2 doesn't use.

`report` says for every step the bits, the GB read and the time, and lists what was chosen automatically.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `seed` | 42 | 0 to 2⁶⁴ − 1 | The clip. The same seed gives the same clip only with the same version on the same kind of card |
| `steps` | 16 | 1 to 10000 | The model is made for 16. Fewer only with a LoRA made for it. Each step takes the same time |
| `sampler_name` ᴬ | euler | ComfyUI's list | euler is the model's own. heun and others compute the model twice per step |
| `scheduler` ᴬ | simple | ComfyUI's list | How the noise falls. simple is the model's own |
| `denoise` ᴬ | 1 | 0 to 1 | Below 1, it keeps part of `latent_image` and computes fewer steps |
| `quality` | balanced | fast, balanced, best | Average bits per expert weight. *fast* 1.4, *balanced* 1.58, *best* 2.25. The first of 16 steps takes 1. *best* reads 40% more |
| `model` | — | wire | From *Load Model* or *Load LoRA* |
| `positive` | — | wire | The encoded prompt; for several clips, all prompts |
| `latent_image` | — | wire | From *Empty Latent*, or a clip to change |
| `ref_latents` | — | wire | From *Encode References* |

After every step, the node plays the clip as a small, soft picture. It is sharper with [lighttaew2_2.safetensors](../workflows/text-to-video.md#the-preview) by lightx2v in `models/vae_approx`. ComfyUI's setting *Live preview method* switches it off.

Each expert gets 1, 2 or 4 bits, by what it added to the clip one step earlier. Up to 64 reads run at once.

`latent` goes to *Decode* and to ComfyUI's nodes, `samples` to the decoders of MAGI-2-ComfyUI and ComfyUI-MAGI2Wrapper.

## MAGI-2 Home Sampler (Advanced)

*MAGI-2 Home Sampler* with the settings of ComfyUI's *KSampler (Advanced)*, and with those of MAGI-2. The rest is explained under [MAGI-2 Home Sampler](#magi-2-home-sampler).

| Setting | Default | Range | What it does |
|---|---|---|---|
| `add_noise` ᴬ | enable | enable, disable | disable: `latent_image` already holds noise, from a sampler that stopped earlier |
| `noise_seed` | 42 | 0 to 2⁶⁴ − 1 | Like `seed` |
| `cfg` | 1 | 0 to 100, steps of 0.1 | MAGI-2 was made for 1, without a negative prompt. Any other value: twice the time |
| `start_at_step`, `end_at_step` ᴬ | 0, 10000 | 0 to 10000 | Computes only these steps |
| `return_with_leftover_noise` ᴬ | disable | disable, enable | enable: leaves the noise in, for the next sampler |
| `bits` | auto | text | auto: as `quality` says. A number from 1 to 4: all steps after the first. A plan for each step, such as `1*1+2.25*15`. `rise`: more bits where the SSD is fast enough; the same seed then gives another clip on another PC |
| `video_shift`, `audio_shift` ᴬ | 7, 3 | 0.01 to 1000, steps of 0.1 | higher: more steps at high noise, for picture and sound |
| `negative` | — | wire | A negative prompt, used only if `cfg` is not 1 |
| `noise` | — | wire | Your own noise, instead of `noise_seed` |
| `sampler` | — | wire | Your own sampler, instead of `sampler_name` |
| `sigmas` | — | wire | Your own noise levels, from 1 to 0, instead of `steps` and `scheduler` |

The sound has its own noise level and is as far as the picture in every step.

## MAGI-2 Home Variation

More clips like the one you like. Connect it to `noise` of *Sampler (Advanced)* and leave prompt, size, length and steps as they were. Example: `magi2_home_variations.json`. [How to use it](../workflows/variations.md)

| Setting | Default | Range | What it does |
|---|---|---|---|
| `clip_seed` | 42 | 0 to 2⁶⁴ − 1 | The seed of the clip you like. The sampler's own seed is then not used |
| `variation` | 0.2 | 0 to 1 | How different the new clip is. 0: the same clip. 1: another clip |
| `variation_seed` | 1 | 0 to 2⁶⁴ − 1 | Each number gives another variation. With `batch_size` 4 in *Empty Latent*, one run makes four |
| `sound_variation` ᴬ | -1 | -1 to 1 | The same for the sound. -1: as `variation` |

## MAGI-2 Home Generation

One clip for *MAGI-2 Home Run Together*. It has the inputs of [MAGI-2 Home Sampler](#magi-2-home-sampler) and computes nothing by itself.

Give every generation its own *Text Encode* and *Empty Latent*. With several prompts or a `batch_size` above 1, it counts as several generations.

## MAGI-2 Home Generation (Advanced)

One clip for *MAGI-2 Home Run Together*. It has the inputs of [MAGI-2 Home Sampler (Advanced)](#magi-2-home-sampler-advanced) and computes nothing by itself.

Give every generation its own *Text Encode* and *Empty Latent*. With several prompts or a `batch_size` above 1, it counts as several generations.

## MAGI-2 Home Generation (Custom)

One clip for *MAGI-2 Home Run Together*, with the inputs of ComfyUI's *SamplerCustomAdvanced*. It computes nothing by itself.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `noise`, `sampler`, `sigmas` | — | wire | From ComfyUI's own nodes |
| `guider` | — | wire | Made with `MODEL` of *MAGI-2 Home for KSampler*. Several generations may share one |
| `latent_image` | — | wire | From *Empty Latent*. With a `batch_size` above 1, it counts as several generations |

## MAGI-2 Home Run Together

Computes several clips in one run, each with its own prompt, size, length, frame rate, steps, seed and sampler. They share the reading from the SSD: with a slow SSD that saves time, with a very fast one little.

Connect one *Generation* per clip. To add a clip, copy a *Generation* with its prompt and latent and paste with Ctrl+Shift+V, which keeps the wires.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `generation_1`, `generation_2` … | — | wire | Up to 100, from the *Generation* nodes. Each clip can have its own LoRAs. The memory settings of the first one's *Load Model* count for all. Clips with another model file run after the others. A new slot appears when the last one is connected |
| `at_once` ᴬ | 0 | 0 to 100 | How many are computed at the same time; when one is finished, the next one starts. 0: as many as are fastest and fit on the card. Your own number is always tried first; if the card gets full, fewer are computed at once |

`latents` goes to one *Decode* and one *Save Video* for all. `report` has a line per clip and the time of the run. If a clip fails, the others go on, and the report says why.

Every clip gets the same bits as in a run of its own. It can still differ a little from the one made alone if the pieces for all clips don't fit (the report says so), with *dpm_adaptive*, and with `bits` at *rise*.

## MAGI-2 Home for KSampler

Turns the model into a `MODEL` for ComfyUI's *KSampler*, *SamplerCustomAdvanced* and other nodes. Use euler, simple, 16 steps, cfg 1.

ComfyUI makes the noise, so a seed gives another clip than in *MAGI-2 Home Sampler*.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `model` | — | wire | From *Load Model* or *Load LoRA* |
| `text_encoder` | — | installed files | What `CLIP` uses, for ComfyUI's *CLIP Text Encode* |
| `quality` | balanced | fast, balanced, best | As in *MAGI-2 Home Sampler* |
| `bits` ᴬ | auto | text | As in *MAGI-2 Home Sampler (Advanced)* |
| `audio_shift` ᴬ | 3 | 0.01 to 1000, steps of 0.1 | higher: more steps at high noise, for the sound |
| `ref_latents` | — | wire | From *Encode References* |

`audio_vae` decodes the sound with ComfyUI's own nodes.

## MAGI-2 Home Attention

Cheaper attention, between *Load Model* or *Load LoRA* and the sampler. Experimental. It changes the picture a little, and can change what happens. Without this node, and with `method` on full, every token meets every other token.

Choose `method`; the node sets the rest, and the report shows what it used. The node shows only the inputs that the method uses. Values that you set stay, also hidden ones and those in saved workflows. If something runs differently from what you chose, the first lines of the report say CHANGED and why.

It is faster only when the card, not the SSD, sets the pace: long or large clips, or experts in RAM. *Time Estimate* counts it. Sound and text always use full attention.

- **mamad 0.7**, our own, for RTX 50: compares about 1 in 5 pairs exactly, chosen token by token in every step; the rest counts through averages. Sound, text and references are always exact, and the first frame gets more pairs than the rest. Clips of more than 5 seconds at 12.5 fps, larger than 1280×720 or computed in pieces use version 0.5 instead. Version 0.6 runs on RTX 30 and 40, in very small clips, and when the card has no room for 0.7. The report says so. On older cards it is much slower than full attention. If you see specks or dark spots, use full. [Mamad-Attn](../workflows/attention.md#mamad-attn)
- **mamad**: version 0.5, for RTX 30, 40 and 50. Saved workflows keep it and give the same clip.
- **sol**, **spark** and **spark adaptive** need a current ComfyUI. Parts of references can be left out. A clip that is computed in pieces gets full attention, and a clip that has begun cannot change to pieces when the card gets full: after the `retries` of *Load Model*, it stops with an error.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `method` | full | full, mamad 0.7, mamad, sol, spark, spark adaptive | mamad 0.7 chooses single tokens to compare exactly. sol does so with the blocks of 64 tokens that score high. spark groups similar tokens first and keeps a fixed share of the blocks. spark adaptive groups them and chooses by `tau`. |
| `tau` ᴬ | 0 | -10 to 10, steps of 0.05 | For sol and spark adaptive. Higher: fewer exact pairs, so faster and further from full attention. 0: automatic, 0.9. For a real 0, type 0.01 |
| `tau_noise` ᴬ | -1 | -1 to 10, steps of 0.05 | For sol and spark adaptive, `tau` at pure noise; it rises to `tau` as the noise falls. 0: `tau` in all steps. -1: automatic, 0 |
| `keep` ᴬ | 0 | 0 to 1 | For spark, the share of the blocks that stay exact. Lower: faster and further from full attention. 0: automatic, 0.3 |
| `extra_tokens` ᴬ | auto | auto, 256, 192, 128, 64, 0 | For sol, single tokens that stay exact beside the blocks. auto: 256 |
| `first_step` ᴬ | 0 | 0 to 10000 | The steps before it use full attention. 0: automatic, step 7 of 16, 4 of 8 or 3 of 6. The first steps decide what happens in the clip. 1: more speed, but the clip will differ from the one with full attention |
| `last_step` ᴬ | 10000 | 1 to 10000 | The steps after it use full attention. 10000: none |
| `full_layers` ᴬ | auto | text | Layers from 0 to 39 that always use full attention. Ranges work: `0-3, 36-39`. Empty: none, except with mamad, where 0, 1, 38 and 39 always do. auto: the method chooses, and the report shows which |
| `model` | — | wire | From *Load Model* or *Load LoRA* |

## MAGI-2 Home Small Steps

Makes the first steps at a smaller size, which is faster. Then the clip is enlarged and finished at its own size. Experimental. An example: *30 seconds at 1280×720*, `magi2_home_30_seconds.json`.

For two smaller sizes, connect the node twice.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `small_steps` | 4 | 0 to 10000 | How many steps are small, counted from the start of the clip, also in a second node. More: faster and a little softer. The last step always has the clip's own size. 0: none |
| `scale` | 0.75 | 0.01 to 1, steps of 0.05 | Width and height of the small steps, as a part of the clip's own. 0.5 damages fine details if it is used for more than the first step |
| `vae` | — | wire | `wan2.2_vae.safetensors`, from *Load VAE*. It enlarges the clip |
| `upscaler` | wan2.2_latent_upscaler_v1_mamad8.safetensors | files in `models/latent_upscale_models`, picture upscaler (mamad8), pixels | How the clip grows. The files stay in latent space: [wan2.2_latent_upscaler_v1_mamad8.safetensors](https://huggingface.co/Mamad8/Wan2.2-Latent-Upscaler) (60 MB, 0.2 s) gives the crisper picture. v2 (224 MB, 1.2 s) keeps straight lines straight, such as window bars, in a slightly softer picture. It is meant for the last enlargement and needs ComfyUI's own *Load VAE* with `wan2.2_vae.safetensors`. Both are ours, [wan2.2_latent_resizer_fp16.safetensors](https://huggingface.co/LBH-123-AI/Wan-latent-Resizer) (102 MB) is LBH's. Choose one, then press *Download*. pixels and *picture upscaler (mamad8)* decode the clip, enlarge it and encode it again: 5.4 s. All times are for 5 s of video at 1280×720 on an RTX 5090 |
| `detail` | 0 | 0 to 1, steps of 0.05 | How crisp the enlarged clip is, with v2. 0: as v2 makes it. 1: as crisp as v1. 0.3 looks closest to a clip made at full size. Needs the file of v1 too, 0.4 s more |
| `model` | — | wire | From *Load Model*, *Load LoRA*, *Attention* or another *Small Steps* |

## MAGI-2 Home Encode Clip

Turns a finished video, from any model or camera, into samples for *Refiner*. *Decode* gives its sound back unchanged.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `fps` ᴬ | 12.5 | 0 to 1000, steps of 0.5 | The clip is brought to this rate, and *Refiner* doubles it. 0: as the clip |
| `width` ᴬ | 0 | 0 to 16,384, steps of 16 | 0: as the clip, at most 1280×720 in area |
| `height` ᴬ | 0 | 0 to 16,384, steps of 16 | 0: as the clip, at most 1280×720 in area |
| `video` | — | wire | From *Load Video* or *Create Video* |
| `vae` | — | wire | `wan2.2_vae.safetensors` |

## MAGI-2 Home Refiner

Makes a finished clip about twice as large and gives it twice the frames, in one step. The sound stays. It goes between the sampler and *Decode*, and needs [two files](../workflows/refiner.md#download-by-hand): press *Download* in the node.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `refiner` | auto | auto, installed files | A file from `models/diffusion_models/magi2_refiner`. auto: BF16 if it is there, otherwise INT8 |
| `size` | about 2.1 times | about 2.1 times, 2 times, same size | about 2.1 times: the sizes that the refiner learned, 896×512 becomes 1920×1088. 2 times: exactly twice. same size: only twice the frames |
| `seed` | 42 | 0 to 2⁶⁴ − 1 | The random numbers of the details |
| `noise` ᴬ | 220 | 1 to 998 | How much is drawn anew. The refiner learned 220. Less stays closer to the clip |
| `text` ᴬ | plain prompt | plain prompt, as in the sampler | plain prompt: encoded once more, in the form that the refiner learned. as in the sampler: saves these seconds |
| `seconds_at_once` ᴬ | 0 | 0 to 10,000, steps of 0.5 | How many seconds of the clip are computed together. 0: the whole clip if the card has room, otherwise parts that overlap |
| `samples` | — | wire | From the sampler, also several clips |
| `positive` | — | wire | The same text as for the sampler |

## MAGI-2 Home Decode

Turns the result into pictures and sound. Connect `images`, `audio` and `fps` to *Create Video*. Several clips become several videos.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `samples` | — | wire | `latent` from any sampler, also from MAGI-2-ComfyUI |
| `vae` | — | wire | The Wan 2.2 VAE |
| `video` ᴬ | all | all, 1 to 100 | The number of one video to decode, if the sampler made several |
| `drop_last_frames` ᴬ | on | on, off | Every clip gets two more frames, which nearly stand still; they are removed here with their sound. With `last_frame` it is four, and without a `first_frame` also the beginning that it needs. *VAE Decode* keeps them |
| `treble_db` | 0 | 0 to 6, steps of 0.5 | More treble for a dull sound. Try 3. Also changes your own sound from `guide_audio`; in a continued clip, only the new part |
| `even_loudness` | off | on, off | Lifts quiet words and lowers loud passages, in each clip |
| `decoding` ᴬ | auto | auto, fast, same as before | auto: faster on RTX 50, with nearly the same picture. fast: also on RTX 30 and 40. same as before: ComfyUI's own way |

If decoding fails, the clip is saved in `output/latents`; *Load Latent* reads it.

## MAGI-2 Home Save Clip

Saves a clip as H.264, H.265 or ProRes in ComfyUI's folder `output`, with a number behind its name. Takes the place of *Create Video* and *Save Video*. Needs FFmpeg.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `codec` | H.264 | H.264, H.265, ProRes | H.264 plays everywhere, H.265 makes smaller files, ProRes is for video editors |
| `quality` | high | small, normal, high, very high | Higher keeps more detail and makes a larger file |
| `fits_discord` | off | on, off | The best H.264 quality under 10 MB. Replaces `codec`, `quality`, `ten_bit` and `sound`. Takes a little longer |
| `filename_prefix` ᴬ | MAGI-2 | text | The name before the number |
| `ten_bit` ᴬ | off | on, off | Finer gradients, if your player shows them. ProRes always has them |
| `sound` ᴬ | AAC | AAC, lossless | AAC for sharing, lossless for editing |
| `show_settings` | off | off, on, on with the seed | A line below the picture: size, seconds, steps, LoRA strength, attention, card and the time from *Run* to the finished clip. The picture stays as it is |
| `keep_workflow` ᴬ | on | on, off | Puts prompt and workflow into the file. The file then also tells your card, RAM, SSD speed and the time of each step. Off: before you share private settings |
| `images` | — | wire | From *Decode* |
| `fps` | — | wire | From *Decode*, so that picture and sound stay together |
| `audio` | — | wire | From *Decode*. Empty: a silent clip |

## MAGI-2 Home Join Clips

Clips in a row become one film, from any program. Connect *Save Video*. Example: `magi2_home_join.json`. [How to use it](../workflows/join.md)

The first clip decides size and frame rate. A clip without sound stays silent at its place.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `folder` | empty | text | All videos of this folder, in the order of their names, after the connected clips. A full path, or a folder in ComfyUI's output or input folder. Save the film into another one, or it is part of the next film |
| `transition` | cut | cut, dissolve, through black | dissolve: the clips overlap, so each transition makes the film shorter. through black: half of the time at the end of one clip, half at the start of the next |
| `seconds` | 0.5 | 0 to 60, steps of 0.1 | Length of the transition, at most half of the shorter clip |
| `frame_fit` | pad | pad, crop | For clips of another shape. pad: black bars. crop: fills the picture |
| `same_loudness` | on | on, off | All clips as loud as the first one with sound, changed by at most 12 dB |
| `quality` | high | high, lossless | high: MP4, plays everywhere. lossless: a large MOV for further editing |
| `cut_start`, `cut_end` ᴬ | empty | text | Seconds to cut off each clip: `0.5, 0, 1`. One number: for all clips |
| `sound_fade` ᴬ | 0.02 | 0 to 5, steps of 0.01 | For *cut*: seconds in which one sound passes into the next, against clicks |
| `width`, `height` ᴬ | 0 | 0 to 16,384, steps of 2 | 0: those of the first clip |
| `film_fps` ᴬ | 0 | 0 to 1000 | Frames per second of the film. 0: those of the first clip |
| `fps` ᴬ | 12.5 | 0.1 to 1000 | Only for clips that come as pictures. Connect `fps` of *MAGI-2 Home Decode* |
| `clips` | — | wire | Videos or pictures, in the film's order. A new slot appears when the last one is connected. Several clips from one *Decode* need only one slot |
| `audio` | — | wire | The sound of clips that come as pictures |

[What stays unchanged, bit for bit](../workflows/join.md#what-stays-unchanged)

## MAGI-2 Home Try Values

One Run makes everything behind this node once for every value. *Compare Clips* shows the results with their values. Connect `value` to a setting of any node. Example: `magi2_home_try_values.json`. [How to use it](../workflows/try-values.md)

| Setting | Default | Range | What it does |
|---|---|---|---|
| `values` | empty | text | `0.4, 0.6, 0.8` or `euler, lcm`. `1-4`: 1, 2, 3, 4. `0.2-0.8:0.2`: in steps of 0.2. `on, off`: a switch. `all`: every choice of a menu. Prompts: one per line |
| `place` ᴬ | auto | auto, columns, rows | With two of these nodes: where its values stand. auto: the first in columns, the second in rows |

## MAGI-2 Home Compare Clips

Several clips in one video, each with its name below it. Connect *Save Video*. Example: `magi2_home_compare.json`.

Sizes, lengths and frame rates may differ: a shorter clip holds its last picture.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `names` | empty | text | One line per clip, for example its settings |
| `layout` | auto | auto, side by side, one above the other, grid, moving line, difference, one after the other | auto: as large as possible on a PC and on a phone. moving line: the clips lie on each other, a line moves between them. difference: what each clip has other than the first, black is the same. one after the other: each with its own sound |
| `sound_from` | 1 | 0 to 3200 | Whose sound you hear. 0: silent. If that clip has none, the next one that has |
| `zoom` | 1 | 1 to 64, steps of 0.1 | Enlarges the same part of all clips |
| `zoom_x` ᴬ | 0.5 | 0 to 1 | The middle of that part, from 0 (left, top) to 1 (right, bottom) |
| `zoom_y` ᴬ | 0.5 | 0 to 1 | The middle of that part, from 0 (left, top) to 1 (right, bottom) |
| `zoom_shows` ᴬ | only the part | only the part, whole picture and part | Only the part, or the whole picture and the part |
| `line_seconds` ᴬ | 4 | 0 to 3600, steps of 0.1 | How long the moving line takes to both sides and back. 0: it stays in the middle |
| `difference_strength` ᴬ | 4 | 0.1 to 255, steps of 0.1 | How much brighter the difference is shown |
| `name_size` ᴬ | 1 | 0 to 10, steps of 0.1 | 0: no names |
| `width` ᴬ | 0 | 0 to 16,384, steps of 2 | Of the whole video. 0: the clips keep their size, up to 3840 for all together |
| `fps` ᴬ | 12.5 | 0.1 to 1000 | Only for clips that come as pictures. Connect `fps` of *MAGI-2 Home Decode* |
| `columns` ᴬ | 0 | 0 to 3200 | For auto and grid: how many clips stand beside each other. 0: chosen for you |
| `clips` | — | wire | Videos or pictures. A new slot appears when the last one is connected. Several clips from one *Decode* need only one slot. Sizes, lengths and frame rates may differ |
| `audio` | — | wire | The sound of clips that come as pictures. Beside videos only, it replaces the sound |

## MAGI-2 Home Save Latent

Saves video and sound as they come from the sampler, before *Decode*. [*Load Latent*](#magi-2-home-load-latent) opens them again. The numbers stay exactly as they are, so the decoded clip is the same. 5 seconds at 1280×720 take about 12 MB.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `samples` | — | wire | Either output of the sampler. All clips of a batch go into one file, clips of different sizes into one each |
| `filename_prefix` | MAGI-2 | any name | The file's name in `output/latents`. A number is added. `fox/take` goes into the folder `fox` |
| `keep_workflow` ᴬ | on | on, off | The file holds the workflow with your prompt: drop it on the page to open it. Turn off before sharing private settings |

## MAGI-2 Home Load Latent

Loads clips from *Save Latent*, and those that *Decode* saved because it failed.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `file` | — | saved clips | From `output/latents`, the newest first. Clips whose decoding failed come last. A file saved just now appears after pressing *R* |

`samples` goes to *Decode* or *Refiner*. `latent` goes to a sampler: to change the clip with `denoise` below 1, or to do the steps that are missing.

## MAGI-2 Home Sampler (old)

The sampler of version 1, kept for saved workflows. For new ones, use *MAGI-2 Home Empty Latent* and *MAGI-2 Home Sampler*, which explain the same settings.
