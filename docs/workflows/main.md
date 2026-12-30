# The main workflow

Up to 30 seconds with sound in one go, 720×512, 8 steps with [Alissonerdx's LoRA](lora-8-steps.md).

**File:** `magi2_home_main.json`

## Steps

1. In ComfyUI, open *Templates*, then *ComfyUI-MAGI2-Mamad*, then *Main workflow (start here)*.
2. Press *Download* in *Load Model*. It fetches all files of the workflow.
3. For a first try, set `seconds` to 5 and press *Only shot 1*: the prompt describes 30 seconds, this makes its first 8.
4. Press Run.

## Your own prompt

Keep the form of the example, change what it says:

| Part | What to write |
|---|---|
| First lines | title, duration, style |
| SUBJECT | each person with a name, a look and clothes |
| ENVIRONMENT | the place |
| AUDIO | speech, music, sounds |
| SHOT 1, 2, 3 | start and end, what happens at which second, the camera |
| NEGATIVE CONSTRAINTS | what must not appear |

About 10 seconds per shot. If `seconds` and the shots differ, *Empty Latent* says so and offers to change one of them. [More on prompts](../prompts.md)

## Your own people

1. Choose a picture in *ref_1*, below the prompt. It switches itself on.
2. Press *Use the picture* under the prompt. The description of that person becomes this line:

```
ref_1 Named [Bruno]: real face and body, consistent throughout.
```

Do the same in *ref_2* to *ref_4* for up to four people. Another name: change it in this line and in the shots. To leave a person out again, select the picture and press Ctrl+B. Every picture makes each step longer.

## Go on with a finished clip

Under the clip in *Save Video*, press *Continue it*, *Change some seconds* or *Improve it*. The example for it opens with your clip.

## Faster, or more detail

| You want | Setting | Node |
|---|---|---|
| faster | fewer `seconds` | *Empty Latent* |
| faster, less exact | `first_step` 2 | *Attention* |
| more detail | `width` 1280, `height` 720 | *Empty Latent* |

[Time estimate](time-estimate.md) calculates the time for your PC.

## What the workflow sets

| Setting | Node | Value |
|---|---|---|
| `strength_model`, `skip_layers` | *Load LoRA* | 0.8, `0,1,38,39` |
| `method`, `first_step` | *Attention* | `mamad`, 5: [Mamad-Attn](attention.md#mamad-attn) from step 5 |
| `small_steps`, `scale` | the two *Small Steps* | 1 and 0.5, then 6 and 0.75: step 1 at half the size, steps 2 to 6 at three quarters |
| `upscaler` | the two *Small Steps* | [wan2.2_latent_upscaler_v1_mamad8](https://huggingface.co/Mamad8/Wan2.2-Latent-Upscaler): stays in latent space, 0.1 s. For cleaner fine lines, such as window bars, choose *pixels* or *picture upscaler (mamad8)*: they decode and encode the clip, which takes seconds |
| `steps`, `bits` | *Sampler (Advanced)* | 8, `2.25*8` |
