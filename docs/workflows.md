# All workflows

In ComfyUI, they are under *Templates*, *ComfyUI-MAGI2-Mamad*. Or get one here and drop the file into ComfyUI.

## Just tell me what to use

| I want | Workflow | 5 seconds on an RTX 5090 | On a smaller card |
|---|---|---|---|
| to try an idea | [8 steps](workflows/lora-8-steps.md) | 1 min 24 s | 8 GB: set 640×368, 1 min 54 s ¹ |
| a good clip | [Text to video](workflows/text-to-video.md) | 2 min 4 s | from 12 GB. RTX 4090: 3 min 45 s |
| the best quality | [Text to video](workflows/720p.md#best-quality-16-steps), set to 1280×720 | 5 min 15 s ² | from 12 GB. RTX 4090: 7 min 43 s |
| 1280×720, sooner | [1280×720](workflows/720p.md#faster) | 2 min 1 s | from 12 GB |

¹ RTX 5090 limited to 8 GB. A slower card takes longer. ² Limited to 24 GB. [Your PC](your-pc.md) shows what fits.

## From a text

| | Workflow | What it makes | File |
|---|---|---|---|
| <img src="../workflows/magi2_home_t2v.jpg" width="120" alt=""> | **[Text to video](workflows/text-to-video.md)** | 5 seconds at 896×512 in 16 steps: the best quality | [Download](../workflows/magi2_home_t2v.json) |
| <img src="../workflows/magi2_home_lora_8_steps.jpg" width="120" alt=""> | **[8 steps](workflows/lora-8-steps.md)** | the same in half the steps | [Download](../workflows/magi2_home_lora_8_steps.json) |
| <img src="../workflows/magi2_home_small_steps.jpg" width="120" alt=""> | **[1280×720](workflows/720p.md#faster)** | more detail, 8 steps | [Download](../workflows/magi2_home_small_steps.json) |
| <img src="../workflows/magi2_home_tall_small_steps.jpg" width="120" alt=""> | **[Tall, for phones](workflows/720p.md#faster)** | 720×1280, 8 steps | [Download](../workflows/magi2_home_tall_small_steps.json) |
| <img src="../workflows/magi2_home_25_fps.jpg" width="120" alt=""> | **[25 fps](faq.md#125-or-25-frames-per-second)** | smoother movement, 8 steps | [Download](../workflows/magi2_home_25_fps.json) |
| <img src="../workflows/magi2_home_30_seconds.jpg" width="120" alt=""> | **[30 seconds](workflows/30-seconds.md)** | one long clip at 1280×720, 8 steps. Experimental | [Download](../workflows/magi2_home_30_seconds.json) |
| <img src="../workflows/magi2_home_scenes.jpg" width="120" alt=""> | **[Several scenes](workflows/scenes.md)** | one clip, scene by scene; make a bad one again. Experimental | [Download](../workflows/magi2_home_scenes.json) |
| <img src="../workflows/magi2_home_still_picture.jpg" width="120" alt=""> | **[A still picture](workflows/text-to-video.md)** | one picture: `seconds` at 0 | [Download](../workflows/magi2_home_still_picture.json) |

## From your picture, video or sound

| | Workflow | What it makes | File |
|---|---|---|---|
| <img src="../workflows/magi2_home_first_frame.jpg" width="120" alt=""> | **[Start with your picture](workflows/first-picture.md)** | your picture begins to move, 16 steps | [Download](../workflows/magi2_home_first_frame.json) |
| <img src="../workflows/magi2_home_first_frame_small_steps.jpg" width="120" alt=""> | **[Start with your picture, 1280×720](workflows/first-picture.md#faster-at-1280720)** | the same, larger, 8 steps | [Download](../workflows/magi2_home_first_frame_small_steps.json) |
| <img src="../workflows/magi2_home_first_last_frame_lora_8_steps.jpg" width="120" alt=""> | **[Start and end with your pictures](workflows/first-picture.md#the-last-picture)** | the way from one picture to the other, 8 steps. Experimental | [Download](../workflows/magi2_home_first_last_frame_lora_8_steps.json) |
| <img src="../workflows/magi2_home_continue_lora_8_steps.jpg" width="120" alt=""> | **[Continue a clip](workflows/continue.md)** | your clip goes on, 8 steps. Experimental | [Download](../workflows/magi2_home_continue_lora_8_steps.json) |
| <img src="../workflows/magi2_home_guide_audio.jpg" width="120" alt=""> | **[A video for your sound](workflows/your-sound.md)** | your sound stays, the model makes the video | [Download](../workflows/magi2_home_guide_audio.json) |
| <img src="../workflows/magi2_home_first_frame_guide_audio.jpg" width="120" alt=""> | **[Your picture speaks](workflows/your-sound.md#with-your-picture)** | the person in your picture speaks or sings your sound, 8 steps | [Download](../workflows/magi2_home_first_frame_guide_audio.json) |

## With references

All experimental: make several seeds and keep the best.

| | Workflow | What it makes | File |
|---|---|---|---|
| <img src="../workflows/magi2_home_references.jpg" width="120" alt=""> | **[Follow a movement](workflows/references.md)** | somebody else does what the person in your video does | [Download](../workflows/magi2_home_references.json) |
| <img src="../workflows/magi2_home_references_small_steps.jpg" width="120" alt=""> | **[A person or object](workflows/references.md#a-person-at-1280720-8-steps)** | from your picture into a new scene, 1280×720, 8 steps | [Download](../workflows/magi2_home_references_small_steps.json) |
| <img src="../workflows/magi2_home_voice.jpg" width="120" alt=""> | **[A given voice](workflows/references.md#a-voice)** | new words with the voice from your sound | [Download](../workflows/magi2_home_voice.json) |
| <img src="../workflows/magi2_home_references_lora_prompts.jpg" width="120" alt=""> | **[Several pictures, several clips](workflows/references.md#several-pictures-several-prompts-8-steps)** | up to 8 pictures, one clip per prompt, 8 steps | [Download](../workflows/magi2_home_references_lora_prompts.json) |

## Several clips in one run

| | Workflow | What it makes | File |
|---|---|---|---|
| <img src="../workflows/magi2_home_several_seeds.jpg" width="120" alt=""> | **[Four clips to choose from](workflows/several-clips.md#one-prompt-several-seeds)** | one prompt, four seeds, 8 steps | [Download](../workflows/magi2_home_several_seeds.json) |
| <img src="../workflows/magi2_home_several_prompts.jpg" width="120" alt=""> | **[Several prompts](workflows/several-clips.md)** | one clip per prompt | [Download](../workflows/magi2_home_several_prompts.json) |
| <img src="../workflows/magi2_home_generations.jpg" width="120" alt=""> | **[Different settings](workflows/different-clips.md)** | each clip with its own size, length and steps | [Download](../workflows/magi2_home_generations.json) |

## Finish and plan

| | Workflow | What it makes | File |
|---|---|---|---|
| <img src="../workflows/magi2_home_refiner.jpg" width="120" alt=""> | **[The refiner](workflows/refiner.md)** | 1920×1088 at 25 fps, in one more step | [Download](../workflows/magi2_home_refiner.json) |
| <img src="../workflows/magi2_home_time_estimate.jpg" width="120" alt=""> | **[Time estimate](workflows/time-estimate.md)** | how long your clip will take, before you start | [Download](../workflows/magi2_home_time_estimate.json) |

## For experts

| | Workflow | What it makes | File |
|---|---|---|---|
| <img src="../workflows/magi2_home_attention.jpg" width="120" alt=""> | **[Cheaper attention](workflows/attention.md)** | less computing for large and long clips | [Download](../workflows/magi2_home_attention.json) |
| <img src="../workflows/magi2_home_ksampler.jpg" width="120" alt=""> | **[ComfyUI's *KSampler*](workflows/comfyui-samplers.md)** | our model in ComfyUI's sampler | [Download](../workflows/magi2_home_ksampler.json) |
| <img src="../workflows/magi2_home_custom_sampler.jpg" width="120" alt=""> | **[ComfyUI's custom sampler](workflows/comfyui-samplers.md)** | *SamplerCustomAdvanced* with your own noise levels | [Download](../workflows/magi2_home_custom_sampler.json) |
| <img src="../workflows/magi2_home_with_magi2_comfyui.jpg" width="120" alt=""> | **[With MAGI-2-ComfyUI](workflows/other-packs.md)** | our sampler between Alissonerdx's nodes | [Download](../workflows/magi2_home_with_magi2_comfyui.json) |
