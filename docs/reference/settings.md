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

## MAGI-2 Home Text Encode

Encodes the prompt with Qwen3.5-27B: 5 to 35 s, 1 GB of card memory. An unchanged prompt is not encoded again.

Describe what happens, one thing after the other, what the camera does and what one hears. Put speech in quotation marks.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `text_encoder` | — | installed files | The Qwen3.5-27B file |
| `prompt` | — | text | The clip. `{a\|b}` picks one at random |
| `references` | — | wire | The pictures, videos and sounds that the prompt calls `ref_1`, `ref_2` or `@Image1`, `@Video1`, `@Audio1` |

The prompt is placed inside the fixed Chinese text of Sand.ai's code. `text` also fits ComfyUI's own samplers. The encoded text of [MAGI-2-ComfyUI](https://github.com/alisson-anjos/MAGI-2-ComfyUI) and [ComfyUI-MAGI2Wrapper](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper) fits our samplers.

## MAGI-2 Home Prompt

Writes the prompt from single fields, in the order that suits MAGI-2. Empty fields are left out. Connect `prompt` to *Text Encode*. [Write a prompt](../prompts.md)

| Setting | Default | Range | What it does |
|---|---|---|---|
| `scene` | empty | text | The place, the light, and who is there: age, hair, clothes |
| `what_happens` | empty | text | One thing after the other. For several scenes, start each on a new line: `Shot 1. …` |
| `camera` | empty | text | "stays still", "follows her from behind" |
| `speech` | empty | text | One line per speaker: `The woman (whispering): They are hard to spot.` |
| `sounds` | empty | text | What one hears besides the voices |
| `music` | none | none, quiet, described in sounds | none writes "No music.", quiet "Quiet music in the background." |
| `style` | empty | text | "realistic", "hand-drawn cartoon" |
| `from_assistant` | empty | text | A finished prompt from an AI assistant, or the JSON of Sand.ai's prompt helper. Used instead of all other fields |
| `layout` ᴬ | sentences | sentences, headings | headings: the fields under the headings of Sand.ai's prompt helper |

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
| `width`, `height` | 896, 512 | 16 to 16384, steps of 16 | The size. Usual: 640×368, 896×512, 1280×720. *Time Estimate* shows what a size costs |
| `seconds` | 5 | 0 to 3600, steps of 0.1 | The length, rounded up to the next one possible. 0: one still picture, without sound |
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

## MAGI-2 Home Scenes

Several scenes, one after the other. Each goes on where the last one ends. [Several scenes](../workflows/scenes.md)

| Setting | Default | Range | What it does |
|---|---|---|---|
| `scenes` | — | text | A line `---` begins the next scene. [Settings for one scene](../workflows/scenes.md#for-one-scene) |
| `name` | scenes | text | The folder in `output/magi2_scenes`. Another name begins a new clip |
| `run` | next scene | next scene, scene again, all scenes | The first one that is missing or outdated; another take with another seed; all that are missing, without stopping |
| `scene` | 0 | 0 to 10000 | Which one *scene again* makes. 0: the last one |
| `width`, `height` | 896, 512 | 16 to 16384, steps of 16 | The size of all scenes |
| `seconds` | 5 | 0.1 to 3600, steps of 0.1 | The length of a scene that has none of its own |
| `vae` | — | wire | The Wan 2.2 VAE |
| `first_frame` | — | wire | The first scene starts with this picture |
| `every_scene` ᴬ | — | text | Stands before the text of every scene |
| `first_seed` ᴬ | 42 | 0 to 2⁶⁴ − 1 | The second scene gets the next one, and so on |
| `fps` ᴬ | 12.5 | 0.01 to 1000 | Frames per second |
| `memory_seconds`, `memory_scale`, `seen_seconds`, `memory_noise` ᴬ | 5, 0.5, 0, 0.08 | | As in [*Continue Clip*](#magi-2-home-continue-clip) |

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

- **mamad**, our own: compares about 1 in 5 pairs exactly, chosen token by token; the rest counts through averages. References are always exact. From 190,000 picture tokens on, such as 30 s at 960×544, it compares fewer pairs. Clips below 2,048 picture tokens get full attention. Made for RTX 30, 40 and 50; on older cards it is much slower than full attention. If you see specks or dark spots, use full. [Mamad-Attn](../workflows/attention.md#mamad-attn)
- **sol**, **spark** and **spark adaptive** need a current ComfyUI. Parts of references can be left out. A clip that is computed in pieces gets full attention, and a clip that has begun cannot change to pieces when the card gets full: after the `retries` of *Load Model*, it stops with an error.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `method` | full | full, mamad, sol, spark, spark adaptive | mamad chooses single tokens to compare exactly. sol does so with the blocks of 64 tokens that score high. spark groups similar tokens first and keeps a fixed share of the blocks. spark adaptive groups them and chooses by `tau`. |
| `tau` ᴬ | 0 | -10 to 10, steps of 0.05 | For sol and spark adaptive. Higher: fewer exact pairs, so faster and further from full attention. 0: automatic, 0.9. For a real 0, type 0.01 |
| `tau_noise` ᴬ | -1 | -1 to 10, steps of 0.05 | For sol and spark adaptive, `tau` at pure noise; it rises to `tau` as the noise falls. 0: `tau` in all steps. -1: automatic, 0 |
| `keep` ᴬ | 0 | 0 to 1 | For spark, the share of the blocks that stay exact. Lower: faster and further from full attention. 0: automatic, 0.3 |
| `extra_tokens` ᴬ | auto | auto, 256, 192, 128, 64, 0 | For sol, single tokens that stay exact beside the blocks. auto: 256 |
| `first_step` ᴬ | 0 | 0 to 10000 | The steps before it use full attention. 0: automatic, step 7 of 16, 4 of 8 or 3 of 6. The first steps decide what happens in the clip. 1: more speed, but the clip will differ from the one with full attention |
| `last_step` ᴬ | 10000 | 1 to 10000 | The steps after it use full attention. 10000: none |
| `full_layers` ᴬ | auto | text | Layers from 0 to 39 that always use full attention. Ranges work: `0-3, 36-39`. Empty: none, except with mamad, where 0, 1, 38 and 39 always do. auto: 0, 1, 38, 39 |
| `model` | — | wire | From *Load Model* or *Load LoRA* |

## MAGI-2 Home Small Steps

Makes the first steps at a smaller size, which is faster. Then the clip is enlarged and finished at its own size. Experimental. An example: *30 seconds at 1280×720*, `magi2_home_30_seconds.json`.

For two smaller sizes, connect the node twice.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `small_steps` | 4 | 0 to 10000 | How many steps are small, counted from the start of the clip, also in a second node. More: faster and a little softer. The last step always has the clip's own size. 0: none |
| `scale` | 0.75 | 0.01 to 1, steps of 0.05 | Width and height of the small steps, as a part of the clip's own. 0.5 damages fine details if it is used for more than the first step |
| `vae` | — | wire | `wan2.2_vae.safetensors`, from *Load VAE*. It enlarges the clip |
| `upscaler` | picture upscaler (mamad8) | picture upscaler (mamad8), pixels, files in `models/latent_upscale_models` | How the clip grows. *picture upscaler (mamad8)*: decoded, enlarged by our network, encoded again. The sharpest, about 7 s for 5 s of video at 1280×720. pixels: the same way with a plain filter. Two files stay in the latents and take 0.1 s, but people who move get less clean edges: [wan2.2_latent_upscaler_v1_mamad8.safetensors](https://huggingface.co/Mamad8/Wan2.2-Latent-Upscaler) (60 MB), LBH's network trained further, and [wan2.2_latent_resizer_fp16.safetensors](https://huggingface.co/LBH-123-AI/Wan-latent-Resizer) (102 MB), LBH's own. Choose one, then press *Download* in the node |
| `model` | — | wire | From *Load Model*, *Load LoRA*, *Attention* or another *Small Steps* |

## MAGI-2 Home Refiner

Makes a finished clip about twice as large and gives it twice the frames, in one step. The sound stays. It goes between the sampler and *Decode*, and needs [two files](../workflows/refiner.md#download-by-hand): press *Download* in the node.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `refiner` | auto | auto, installed files | A file from `models/diffusion_models/magi2_refiner`. auto: BF16 if it is there, otherwise INT8 |
| `size` | about 2.1 times | about 2.1 times, 2 times | about 2.1 times: the sizes that the refiner learned, 896×512 becomes 1920×1088. 2 times: exactly twice |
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

If decoding fails, the clip is saved in `output/latents`; *Load Latent* reads it.

## MAGI-2 Home Load Latent

Loads a clip whose decoding failed, so that it doesn't have to be computed again. *Decode* saves such a clip in `output/latents`. Connect `samples` to *Decode*.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `file` | — | saved clips | A clip from that folder, the newest first |

## MAGI-2 Home Sampler (old)

The sampler of version 1, kept for saved workflows. For new ones, use *MAGI-2 Home Empty Latent* and *MAGI-2 Home Sampler*, which explain the same settings.
