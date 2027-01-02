# Experts profiles (experimental): change the style without a LoRA

[Back to the README](../README.md)

> **Experimental.** It works best in **short scenes**. In our 15 second test with fast movement, the profile also changed the scene, and feathers became soft. (We first blamed the profile for a bird that turned around and for misplaced claws. The model does that without a profile too.) Always compare with `strength` 0 and the same seed, and leave the profile off for a final long video if it looks worse. The example video was made with the first version; newer ones give a slightly different picture. We are still improving it.
>
> **Image to video:** with a real photo as the first frame, the anime profile changed almost nothing in our test. The same prompt and seed without the photo became a drawing, although the prompt asked for 35mm film and real skin. The first frame stays as it is, and the video follows its look. To get a style, use the picture as a **reference** instead (reference to video, example below), or try a first frame that already has the style. (One scene, one seed, Per-Expert 3.4b with the DMD2 LoRA.)

**In short: it finds which parts of the experts work more for each style, and turns them up.**

An experts profile is a small file that pushes MAGI-2 toward a style, such as anime. The model stays as it is: nothing is trained, converted or removed. You need no style word in the prompt.

<p align="center">
  <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/experts_profile_strength.mp4"><img src="../assets/samples/experts_profile_strength.jpg" width="100%" alt="The same scene without a profile, with the anime profile, away from anime, and with strong anime"></a>
  <br><a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/experts_profile_strength.mp4"><strong>Play the video</strong></a>
</p>

*One prompt, one seed, no style word: no profile, anime, realism and strong anime. EntroPack 3.4b, 1024×576. Realism is the anime profile at strength −1, strong anime is strength 2. This clip comes from our first test, which kept an exact value for every neuron; the shared file rounds it to five levels. Whisper understood the spoken sentence in all four.*

> It works with **EntroPack, QTIP and W4A8** models, not with Ternary. We made videos with EntroPack 3.4b, EntroPack 1.7b and QTIP 2-bit on an RTX 5090. W4A8 uses the same calculation as QTIP, but we have not made a video with it yet. Tell us how it goes with other versions.

## Use a profile

1. Get the profiles. In the folder of this node, run:

   ```
   python download_models.py --profiles
   ```

   Or download them from [Hugging Face](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/tree/main/magi2-profiles) and put them in `ComfyUI/models/magi2-profiles`.

   | File | Style |
   | --- | --- |
   | `anime_v2.safetensors` | 2D anime, flatter colors and firmer lines than `anime`. **Set `last_step` to 4** (of 8): with all steps, one of our scenes got small colored dots. Made from 8 scenes, tested on 4 short scenes and one of 15 seconds with Per-Expert 1.8b and the DMD2 LoRA, not yet on other models. Known problem: a seagull had three wings in one test. In a second test with 4 seeds the big seagull was right in all 4 with this profile, and wrong in 1 of 4 without a profile but with anime words in the prompt. Lowering `strength` to 0.7 did not help the small birds. If something has a wrong shape, try another seed |
   | `anime.safetensors` | 2D anime with clean lines, the first version |
   | `realism_v2.safetensors` | Sharp live-action footage with fine detail. **Set `last_step` to 4** (of 8). Tested with Per-Expert 1.8b and the DMD2 LoRA, one seed each: 4 short scenes with the profile in all steps, and one of 15 seconds with `last_step` 4. It helps most when a video comes out like an illustration: a harbor that looked painted became a photo. In the 15 second flight the mountains and the mist looked more natural and the feathers stayed clean. Where the prompt already gives a realistic video, the change is small |
   | `cartoon_3d.safetensors` | 3D animated film. **Experimental. Set `last_step` to 4** (of 8). Tested on 4 short scenes and on one scene with 4 seeds, same model and LoRA, not yet on long scenes. People and animals change the most; a dark sword fight changed little. Known problems: a fighter held two swords at once, and in 1 of 4 seeds a small bird in the background lost its shape at the end. If something has a wrong shape, try another seed |
   | `realism.safetensors` | Live-action film. The first version. It is the same measurement as `anime`, the other way around: the same as `anime` at strength −1 |

   > **Update to 0.2.27 or newer.** Making a profile stopped with an error from 0.2.22 to 0.2.26. Older versions could smear feathers, rock and clouds with `realism` (before 0.2.21) or made styles too weak (0.2.21 to 0.2.24). Now the experts may share the work in another way while every point of the picture keeps its total. In our four short scenes `anime` at `strength` 1 is strong again. **`realism` is still weak in one case:** in a 15 second scene whose prompt already asked for a realistic look, the stains were gone but feathers became softer than without a profile. Use `realism` for prompts that come out too much like a drawing, not for scenes that are already realistic. For cleaner texture set `last_step` to 4 of 8 steps.

2. Open [`t2v_experts_profile.json`](../examples/t2v_experts_profile.json).
3. Choose your model in *Load Model*.
4. Press **R**, choose the profile in **MAGI-2 · Use Experts Profile**, and queue.

In your own workflow, put **Use Experts Profile** between *Load Model* and *Sampler*.

| `strength` | What it does |
| --- | --- |
| `0` | Off. The video is made as if the node were not there |
| `0.5` | A lighter push |
| `1` | Normal. Start here |
| `1.4` | The strongest. Above it almost nothing changes |
| below `0` | Away from the style |

### Only in the first steps

The first steps decide most of the style. `last_step` stops the profile early; 0 uses it in all steps.

<p align="center">
  <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/experts_profile_steps.mp4"><img src="../assets/samples/experts_profile_steps.jpg" width="100%" alt="Four scenes, from top to bottom: no profile, profile in steps 1 to 2, in steps 1 to 4, and in all 8 steps"></a>
  <br><a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/experts_profile_steps.mp4"><strong>Play the video</strong></a>
</p>

*From top to bottom: no profile, only steps 1 and 2, steps 1 to 4, all 8 steps. EntroPack 1.7b, same prompt and seed.*

With 8 steps, **`last_step` 4 gave almost the same style as all steps** in these four scenes. With 2 the picture stayed realistic. The steps without the profile run at the normal speed.

### With your own pictures (reference to video)

<p align="center">
  <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/experts_profile_r2v.mp4"><img src="../assets/samples/experts_profile_r2v.jpg" width="95%" alt="A knight drinks in a tavern: realistic without a profile on the left, drawn with the anime profile on the right" /></a><br />
  <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/experts_profile_r2v.mp4"><strong>Play the video</strong></a> · Reference to video: same reference picture, prompt and seed, without a profile and with `anime`. The reference was a realistic picture of a knight. Per-Expert 1.8b with the DMD2 LoRA, 8 steps, 1280×720, no sound in this comparison
</p>

Connect the picture to *Reference Media* as in [`r2v_low_vram.json`](../examples/r2v_low_vram.json) and put *Use Experts Profile* after *Load Model*. Tested with one reference; we do not know yet how well a face is kept.

### One file for all models

You do not need one profile per model. This file was **made with EntroPack 3.4b and used with 1.7b**, at 1280×720:

<p align="center">
  <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/experts_profile_other_model.mp4"><img src="../assets/samples/experts_profile_other_model.jpg" width="100%" alt="Four scenes with EntroPack 1.7b: without a profile above, with the anime profile below"></a>
  <br><a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/experts_profile_other_model.mp4"><strong>Play the video</strong></a>
</p>

*Above without a profile, below with it. Same prompt and seed, 8 steps, the file you can download.*

And here **the same file with QTIP 2-bit**:

<p align="center">
  <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/experts_profile_qtip.mp4"><img src="../assets/samples/experts_profile_qtip.jpg" width="100%" alt="Four scenes with QTIP 2-bit: without a profile above, with the anime profile below"></a>
  <br><a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/experts_profile_qtip.mp4"><strong>Play the video</strong></a>
</p>

*Above without a profile, below with it. Same prompt and seed, 8 steps, 1280×720. QTIP and W4A8 need version 0.2.20 of the nodes or newer.*

A model may keep its experts in another order, as the **per-expert** EntroPacks do, or have fewer of them. The nodes recognise every expert by its row in the router, which no published version changes, and move the profile with it. A new quantization needs no table of its own.

## Make your own profile

1. Open [`create_experts_profile.json`](../examples/create_experts_profile.json) and choose your model.
2. Fill in the fields:

   | Field | What to write | Example |
   | --- | --- | --- |
   | `file_name` | The name of the new file | `watercolor` |
   | `style` | The look you want | `soft watercolor painting, visible paper, loose brush strokes` |
   | `compare_with` | The look to move away from. Leave it as it is for most styles | `realistic live-action film…` |
   | `scenes` | What happens, **without words about style** | see below |

3. Queue. The panel in the node shows the run, the step, the time left and a moving preview of the first scene in your style after every step. If the preview does not go in the right direction, cancel and describe the style better. When it ends, the file is in `ComfyUI/models/magi2-profiles`.
4. **Look at the clips it made.** The first half shows your style. If they do not look like the style you want, describe it better and make the file again.
5. Press **R** and choose the file in *Use Experts Profile*.

This is a **calibration**, not a training, but it can take a while: 23 minutes on an RTX 5090 with EntroPack 3.4b, longer on a slower PC. You do it once per style. After that you only need the file, and you can share it.

### Your own scenes

Separate the scenes with a line that has only `---`:

```
A young woman walks through a market street and looks at the camera.
---
A knight runs across a stone bridge and swings a sword.
---
A small dog plays with a ball in a garden.
---
A city street at night in the rain, cars pass.
```

You can also save them in a `.txt` file and put its full path in `scenes_file`, for example `C:\scenes\my_scenes.txt`. The file is then used instead of the field. A file without `---` also works: every line is one scene.

Tips for a good profile:

- **Mix the scenes**: people, action, animals and places. With faces only, the style can be weak in a landscape.
- **Keep style words out of the scenes.** Put them in `style`.
- **In `style`, write only how things are drawn.** Do not name people, body parts or objects. With "big expressive eyes" in the style, our first 3D profile put a person who was not in the prompt into a harbor. Without these words that did not happen in 5 clips. A horror style with blood in its words did not add blood either: write such things in your prompt.
- **More scenes take longer.** 2 is the minimum and there is no maximum. Every 4 scenes are one more run.

### From your own pictures or videos

Needs version 0.2.33 or newer and `Wan2.2_VAE.pth` in `ComfyUI/models/vae`. Instead of making clips in your style, the model looks at yours.

1. Put **4 to 8 pictures or videos in one look** in a folder, with different things in them: a person, an animal, action, a place.
2. Open [`create_experts_profile_from_files.json`](../examples/create_experts_profile_from_files.json), choose your model and write the full path of the folder in `folder`.
3. Beside every file put a text file **with the same name** that says what it shows: `1.png` and `1.txt`, `2.mp4` and `2.txt`. Leave `descriptions` empty. Or write the texts in `descriptions`, in the order of the file names, separated by a line with `---`. **The texts must match the files.**
4. In `look`, name the look in a few words, for example `2D anime, clean line art`. Write only how things are drawn.
5. Queue. Then look at the clips: first your files as the model saw them, then the ones they were compared with.
6. In *Use Experts Profile*, choose the file and set `last_step` to 4.

One second from the middle of every video is used. If one file is a picture, every file counts as one picture. Everything is cut to 16:9.

What we saw with 8 anime pictures, on the same four scenes and one seed (Per-Expert 1.8b with the DMD2 LoRA):

| Scene | Only the pictures | Pictures and words in `look` |
| --- | --- | --- |
| Fox | Anime | Anime, but with two tails for a moment at the start |
| Harbor | Drawing | Drawing |
| Sword fight | Almost a photo | Anime |
| Old man | Still realistic | Anime |

> **Early test.** Our pictures were made with MAGI-2 itself, which is the easy case. We have not tried drawings or films from elsewhere, and do not know how closely a profile follows a special look. It cannot teach the model a look it does not know; a LoRA can. Use files that you have the right to use.

## Time and size

Measured on an RTX 5090 with 78 GB of RAM and EntroPack 3.4b:

| | |
| --- | --- |
| Make a profile, 4 scenes, 8 steps | 23 minutes |
| Size of the file | 38 MB |
| From 4 pictures, 8 pictures or 4 videos, Per-Expert 1.8b with the DMD2 LoRA | 10, 18 or 21 minutes |
| Clips it makes meanwhile | 8 clips of 1 second at 1280×720 |

How many scenes? 4 were enough for the anime style in all 5 scenes we tried. We suggest 8 to 12 for a profile you want to share, but have not measured how much better it gets.

Using a profile costs a little time in every step. Four clips of 1 second at 1280×720 with EntroPack 1.7b, on a rented RTX 5090:

| | Each step, after the first | Whole run |
| --- | --- | --- |
| Without a profile | 39.7 s | 369 s |
| With a profile | 42.6 s | 362 s |

A step takes about 7% longer. The whole run was not longer here, because loading the model varies more than that.

## How it works

MAGI-2 has 147,456 *experts*, small networks that each know something. Every expert has 2,048 *neurons*. That makes 302 million neurons, and not all of them do the same work in every style.

**Making a profile**

1. The node makes each scene twice, once in your style and once in the other look.
2. While it works, it measures how much each neuron adds to the picture.
3. It compares both sides. A neuron that works more in your style gets a high level, one that works more in the other look gets a low level. Because the scene is the same, most of the difference is the style.
4. It saves one of five levels for every neuron. That is the whole file.

**Using a profile**

The neurons with a high level get more strength and those with a low level get less. The experts of a point may share the work in another way, which carries about half of a style, but every point of the picture keeps the total energy it had, so it does not get too strong or too weak, also in scenes unlike the ones of the profile. Only the picture is changed, not the sound or the text.

Think of a choir: you do not send anybody home, you ask some singers to sing louder and others softer.

Giving some neurons more strength to steer a model is a known idea from language models. This is our version for the experts of MAGI-2.

## Profile, LoRA or embedding?

**A profile is not an embedding.** An embedding changes the text that the model reads. A profile leaves your prompt as it is and changes how strongly the neurons inside the experts work.

| | Experts profile | LoRA | Embedding |
| --- | --- | --- | --- |
| What it changes | The strength of neurons in the experts, while the video is made | The weights of the model | The text that goes into the model |
| Needs a dataset | No, words or a few pictures | Yes | Yes |
| What it takes to make one | A calibration, once per style | A training | A training |
| Needs a word in the prompt | No | Sometimes | Yes |
| Can teach something new | **No**, it uses only what MAGI-2 already knows | Yes | Very little |

## Limits

- **The scene changes too.** The framing, clothes and details are not the same as without the profile.
- **The style is general.** It does not copy one artist or one film. Our anime profile sometimes looks more like a western cartoon.
- **Not with Ternary**, and not with a folder that mixes several EntroPack sizes. Both stop with a clear message.
- **One profile at a time.** With two *Use Experts Profile* nodes in a row, the last one counts.
- A model with neurons removed (pruned) cannot use a profile. One with whole experts removed can, but we have not made a video with such a model.
- Sampling with a profile takes a little longer, see [Time and size](#time-and-size).

## Something is wrong?

| Problem | Try |
| --- | --- |
| The profile is not in the list | Check that it is in `ComfyUI/models/magi2-profiles`, then press **R** |
| *Experts profiles do not work with the Ternary models* | Choose an EntroPack, QTIP or W4A8 model in *Load Model* |
| The style is too weak | Raise `strength` to 1.3 (above about 1.4 nothing more happens), or make the profile with more and different scenes |
| The picture looks strange | Lower `strength` to 0.5 |
| Red nodes | Update the nodes and restart ComfyUI |
