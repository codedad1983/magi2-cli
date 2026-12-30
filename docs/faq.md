# FAQ

## Speed

### How long does a clip take on my card?

5 seconds at 896×512 in 16 steps took 2 min 4 s on an RTX 5090, 3 min 45 s on an RTX 4090 and 9 min 26 s on an RTX 4000 Ada, each with a fast SSD. [More cards](your-pc.md#your-card), [the time for your PC](workflows/time-estimate.md)

### How few steps can I use?

8, with [Alissonerdx's LoRA](workflows/lora-8-steps.md). With fewer, movement and detail suffer. Without a LoRA, keep 16.

### Why do people appear twice or look wrong with Alissonerdx's LoRA?

Set `steps` to 8, `strength_model` to 0.8, `skip_layers` to `0,1` and `first_step` to 5. If a clip still fails, try another seed, or 16 steps without the LoRA.

### Why does a 20-second clip take hardly longer than a 10-second one?

Every step reads the experts from the SSD once, however long the clip is. A longer clip costs more only when the card becomes the slower part.

### Can I use Sol, Spark or Sage attention?

Spark, Sol and our own Mamad-Attn, yes: with the *Attention* node. They save time in large or long clips with a fast SSD. Sage is not built in. [Cheaper attention](workflows/attention.md)

### What is Mamad-Attn?

Our own attention. Each part of the clip is compared exactly only with the parts that matter most to it, which saves time in large and long clips. [Mamad-Attn](workflows/attention.md#mamad-attn)

### Can I do something else while it runs?

Yes. The browser tab shows the time left, then "Finished". For a soft tone or a notification, open ComfyUI's settings and look under *MAGI-2 Home*.

## Quality

### Why does a clip of 5 seconds have 65 frames?

5 seconds at 12.5 frames per second are 63 frames. The nodes compute two more, which nearly stand still, and *Decode* removes them.

### 12.5 or 25 frames per second?

`fps` in *Empty Latent* is 12.5 by default, which can look choppy. 25 is smoother and has twice the frames: with a fast SSD it takes about twice as long, with a slow one hardly longer. The model was made for both.

To compare times with others, compare frames: 5 seconds are 65 at 12.5 frames per second and about 125 at 25.

### Can it do 720p, and how long can a clip be?

Yes: 5 seconds at 1280×720 took 2 min 1 s on an RTX 5090 in [8 steps, the first ones smaller](workflows/720p.md#faster), and 7 min 43 s on an RTX 4090 in 16 steps. 30 seconds took 10 min 39 s on an RTX 5090, in 8 steps. [1280×720](workflows/720p.md), [30 seconds](workflows/30-seconds.md), [the longest clip for your card](your-pc.md#the-longest-clip)

### Can I make a finished clip larger?

Yes, with the *Refiner*: 896×512 at 12.5 frames per second becomes 1920×1088 at 25. [The refiner](workflows/refiner.md)

### Can it make a single picture?

Yes: set `seconds` to 0, or open the workflow [*A still picture*](workflows.md#from-a-text).

### How much quality do I lose below 2 bits?

At 1.58 bits on average, the default, the error in the picture is the same as with 2 bits for every expert, and in the sound about half. The experts that matter most for your clip get 2 or 4 bits, the others 1. [How it works](reference/how-it-works.md#why-it-is-built-this-way)

### The sound is dull. What can I do?

Set `treble_db` in *Decode* to 3: with the same seed, this takes seconds. If quiet words get lost, switch on `even_loudness` there too. For the next clip, describe a [close microphone](prompts.md#speech) in the prompt. With a LoRA, also compare the same seed with `sound_strength` 0 in *Load LoRA*.

### Can I give the last steps more bits?

Yes, with a plan in `bits` of *Sampler (Advanced)*: `2.25*13+4*3` takes 2.25 bits in the first 13 steps and 4 in the last three. The numbers behind the stars must add up to your steps.

### What does "1 bit" mean in the log?

The average bits per expert weight in that step. The first step takes 1, because it hardly changes the clip. With a LoRA and fewer than 10 steps, no expert gets less than 2.

## Your PC

### Does it run on my card?

On NVIDIA cards of the RTX 30, 40 and 50 generation, [from 8 GB](your-pc.md#your-card), and their workstation cards, with 32 GB of RAM or [less](your-pc.md#less-than-32-gb-of-ram).

### Does it run on AMD, Intel, a Mac or an older NVIDIA card?

No. The sampler runs machine code made for the cards above; AMD, Intel, Macs, RTX 20, A100 and H100 cannot load it. [A rented card](without-a-card.md) works. For AMD there is a [fork of Alissonerdx's nodes](https://github.com/patientx/MAGI-2-ComfyUI).

### What do I take for 8, 12, 16, 24 or 32 GB?

With 8 GB, the workflow for 8 steps at 640×368. From 12 GB, the main workflow and 1280×720. More memory allows longer clips. [The table](your-pc.md#what-to-take)

### Does the model have to fit in VRAM or RAM?

No. The nodes read what each step needs from the SSD. 32 GB of RAM are enough, and [less can work](your-pc.md#less-than-32-gb-of-ram). More RAM holds more of the model, so less is read: the steps get shorter if your card waits for the SSD.

### Why is part of my card's memory free?

That is normal, also while the card computes at 99%: the model is read in pieces, so it never has to fill the card. 1 GB stays free for the screen and other programs (`keep_free_gb`), and more is needed only at the peak of a step. If the clip waits for the SSD, more memory in use would not make it faster.

### What do I gain with 128 GB of RAM or more?

With the defaults, a step needs 92 GB of experts, so about 110 GB of RAM are enough. More helps with more bits: `quality` *best* needs 130 GB per step, `min_bits` 4 needs 232 GB.

### Does it wear out my SSD?

No. The nodes only read the model file. But reading for minutes makes it hot. [Keep it cool](your-pc.md#a-slow-ssd)

### Does a second SSD help?

Yes, if your card waits for the SSD: with a copy of the weights on each, the nodes read from both. [How to](your-pc.md#a-slow-ssd)

### The card runs out of memory. What can I do?

Close other programs that use the card, or make the clip smaller or shorter. [Troubleshooting](troubleshooting.md#the-card)

### Does it run on Windows?

Yes. [This check](your-pc.md#windows) tests your PC before you download the weights.

### Are the nodes in my language?

In Chinese, Japanese, Korean, French, Spanish, Portuguese, Russian, Italian and Turkish, besides English. They follow the language chosen in the settings of ComfyUI; reload the page after changing it. *Idea* takes [your idea in any language](workflows/idea.md).

The notes of the examples too; a workflow you save keeps them in English, so you can share it with anyone. Reports and errors stay in English.

A wrong or odd translation? [Open an issue](https://github.com/mamad8c/ComfyUI-MAGI2-Mamad/issues) with the text and a better one.

## Waiting for a clip

### How do I know that a clip is finished?

The browser tab shows the time left, then *Finished* or *Stopped* until you look at the page again. In ComfyUI's settings, under *MAGI-2 Home*, you can add a soft tone and a notification from your system, for every run or for the last one of the queue.

### Why does my browser show no notification?

Browsers allow notifications if you open ComfyUI at `localhost` or over https, and allow them for the page. The tone works at every address.

## Updates

### How do I update?

When a new version is out, *Load Model* says so. Click the line, press *Update*, then restart ComfyUI.

Or close ComfyUI and start the installer in the folder of these nodes: `install_windows.bat` on Windows, `python3 installer.py` on Linux.

### Can I switch this off?

Yes, in ComfyUI's settings: *Say when a new version is out*. Then the nodes don't ask GitHub for new versions.

## Files

### Which file do I download?

*Download* in *Load Model* proposes the best one for your SSD, from 113 to 318 GB. [Which weights?](weights.md)

One is enough. It goes into `models/diffusion_models`, and *Download* puts it there together with the other files.

### Can the files lie on another drive?

Yes, best on your fastest. If ComfyUI's own drive is full, *Load Model* offers the others with one press. It makes the folder `ComfyUI-models` there and notes it in `user/magi2_home/drives.json`; delete that file to undo it. To choose the folder yourself: in ComfyUI's folder, write the place into `extra_model_paths.yaml` and restart ComfyUI. *Download* then offers this folder too.

```yaml
magi2:
    diffusion_models: 'D:/models'
```

### Can I use the files of Alissonerdx or mesmertech?

Yes, and then you need no other weights. The names tell whose they are: `magi2_1-2-4bit` is ours, `magi2_qtip_…`, `magi2_w4a8_int` and `entropack_…` are by Alissonerdx, *INT4 ConvRot* is by mesmertech. All are made from Sand.ai's MAGI-2. [Which weights?](weights.md)

### Does your file work in other nodes?

It is made for ours.

### I only want 4 bits. Which file?

Alissonerdx's `magi2_w4a8_int.safetensors`: 275 GB instead of our 318 GB. [Which weights?](weights.md)

### Which 4 bits are in your file?

Neither INT4 nor FP4: each expert is stored as a 2-bit trellis code and a second one of 2 bits that refines it. The card unpacks both to 8 bits. [The file](reference/how-it-works.md#the-file)

### Which LoRA do I take, and with which loader?

For 8 steps: `magi2_dmd2_v3_4-6step_WIP_g0042.safetensors` by Alissonerdx. *Download* has it. *MAGI-2 Home Load LoRA* goes between *Load Model* and the sampler. [8 steps with Alissonerdx's LoRA](workflows/lora-8-steps.md)

### Why is the model so big if only a part of it is active?

A token uses only 8 of the 256 experts of a head, but other tokens use others. [How it works](reference/how-it-works.md#the-model)

## Prompts, pictures and sound

### Do I have to rewrite my prompt?

The nodes use it as you write it, so write in detail. [Write a prompt](prompts.md)

### Can I leave out the picture nodes?

Yes: select *Load Image* and press Ctrl+B. If no reference is left, also switch off *References* and *Encode References*.

### Does it work with *KSampler* and other MAGI-2 nodes?

Yes. [ComfyUI's own samplers](workflows/comfyui-samplers.md), [with other MAGI-2 nodes](workflows/other-packs.md)

### Do files for the MAGI-2 preview work?

No, neither its weights nor its LoRAs: the preview is another model.

## Licence

### Can I use it commercially?

No, the weights and the nodes are for non-commercial use only. For the videos that you make, read the [licence](../README.md#licence).
