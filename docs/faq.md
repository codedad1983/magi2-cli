# FAQ

## Speed

### How long does a clip take on my card?

5 seconds at 896×512 took 2 min 11 s on an RTX 5090 with 24 GB in use, 3 min 45 s on an RTX 4090 and 9 min 26 s on an RTX 4000 Ada, each with a fast SSD. The *Time Estimate* node calculates the time for your PC. [All times](results.md#clips), [Time estimate](workflows/time-estimate.md)

### Can I use 4 or 6 steps?

6 steps, yes, with Alissonerdx's LoRA, as a fast preview: six of our seven clips looked right, and a fast dance failed. An RTX 5090 with an SSD at 3.5 GB/s took 3 min 45 s instead of 6 min 56 s, and 1 min 10 s per clip with four prompts in one run. With an SSD at 11.4 GB/s, it was 1 min 16 s instead of 2 min 11 s. 4 steps failed in our tests. [6 steps with Alissonerdx's LoRA](workflows/lora-6-steps.md)

### Why do people appear twice or look wrong with Alissonerdx's LoRA?

Often because of 4 steps, or because the LoRA's layers 0 and 1 are used: take 6 steps and set `skip_layers` to `0,1`. In our street market at 1280×720, both clips with 4 steps failed, and so did all four 6-step clips with layers 0 and 1; without them, both looked right. If a clip still fails, try another seed, or 16 steps without the LoRA. [6 steps with Alissonerdx's LoRA](workflows/lora-6-steps.md)

### Can I make several clips at once?

Yes, from several prompts or seeds, or with a different size and length for each. They share the reading from the SSD: on an RTX 5090 with an SSD at 3.5 GB/s, four together took 2 min 11 s each, one alone 6 min 56 s. Each further clip at 896×512 needs 2.84 GB of card memory; what does not fit runs in the next round. The preview shows them all. [Several clips](workflows/several-clips.md)

### Why does a 20-second clip take as long as a 10-second one?

Because the SSD sets the pace: every step reads the experts once, however long the clip is. By our estimate, 5, 10 and 20 seconds at 640×368 take 3 min 20 s, 3 min 24 s and 3 min 36 s, in 8 steps on an RTX 5090 with an SSD at 3.5 GB/s. A longer clip costs more only when the card becomes the slower part. [Time estimate](workflows/time-estimate.md)

### Can I use Sol, Spark or Sage attention to make it faster?

Spark, Sol and our own Mamad-Attn, yes, as an experiment: the *Attention* node. It saves time only when the card, not the SSD, sets the pace, for example with a long or large clip and a fast SSD. Sage is not built in. [Cheaper attention](workflows/attention.md)

## Quality

### Is it better than other video models?

We have not compared it with any. Look at [our clips](../samples/README.md), and at [what failed](results.md#what-was-judged).

### Which card and settings made your clips?

They stand under every clip: prompt, size, seed, card, RAM and time. [Clips](../samples/README.md)

### Is it 12.5 or 25 frames per second? Why do clips look choppy?

Both, you choose: `fps` in *Empty Latent* is 12.5 by default, which can look choppy. 25 means twice the frames. With a fast SSD that takes twice as long: 4 min 35 s instead of 2 min 20 s for 5 seconds at 896×512 in 16 steps, on an RTX 5090 with an SSD at 10 GB/s. With 3.5 GB/s it is only 5% longer, by our estimate. We tested 25 with one clip; all our other clips and times are at 12.5. [Settings](reference/settings.md#magi-2-home-empty-latent)

### How long can a clip be? Can it do 720p?

30 seconds at 1280×720 took 10 min 39 s on an RTX 5090, in 8 steps, six of them smaller. [30 seconds](workflows/30-seconds.md)

5 seconds at 1280×720 in 16 steps took 5 min 15 s on an RTX 5090 with 24 GB in use and 7 min 43 s on an RTX 4090. In a crowd at this size, a small face can smear for a few frames. One clip of 10 seconds at 896×512 took 7 min 11 s on an RTX 5090 with 24 GB in use, 32 GB of RAM and an SSD at 3.7 GB/s. It runs through without a break, but a suitcase disappears behind a passer-by. With a faster SSD, the length counts more.

Longer clips fit too: by our calculation, up to 44 seconds at 1280×720 with a 24 GB card and 32 GB of RAM. With 16 steps, all at full size and with full attention, 30 seconds take about 83 minutes on an RTX 5090, also calculated. [The longest clip for your card](your-pc.md#the-longest-clip), [1280×720](workflows/720p.md)

### How much quality do I lose below 2 bits?

At our 1.58 bits on average, the error in the picture is the same as with 2 bits for every expert, and in the sound about half. The experts that matter most for your clip get 2 or 4 bits, the others 1. At 1.25 bits on average, people in the background changed. [How it works](reference/how-it-works.md#why-it-is-built-this-way)

### Do more bits make the sound clearer?

No. The same dialogue with 1.58, 2.25 and 4 bits has the same dull treble, measured above 8 kHz, but took 2 min 40 s, 3 min 54 s and 8 min 34 s. It comes from the model or its sound decoder. We tried one scene with one seed.

### Can I give the last steps more bits?

Yes, type a plan into the sampler's `bits`: `2.25*13+4*3` takes 2.25 bits in the first 13 steps and 4 in the last three. The numbers behind the stars must add up to your steps. More bits mean more to read; we have not compared whether such a plan looks better. [`bits`](reference/settings.md#magi-2-home-sampler-advanced)

### What does "1 bit" mean in the log?

How many bits each weight of the experts has on average in that step. Fewer bits are read faster and are less exact. The first step takes 1 bit, because it hardly changes the clip. Later, the experts that matter most for your clip get 2 or 4 bits and the others 1, on average 1.58. With a LoRA and fewer than 10 steps, no expert gets less than 2, unless you type `bits` yourself. [`quality` and `bits`](reference/settings.md#magi-2-home-sampler)

### Does the clip keep the colours of my picture?

Yes, as far as we could measure. In four clips with a first and a last picture, the average colour of the first frame was at most 0.7 of 255 away from its picture, and that of the last frame at most 1.3. Faded and dark pictures stayed as they were. [Start or end with your picture](workflows/first-picture.md)

## Your PC

### Does it run on my card?

Yes, if it is an NVIDIA card of the RTX 30, 40 or 50 generation. We tested 20 to 48 GB; for less, see the next question. Of the RTX 30 generation we tested only an A40, not an RTX 3090. [Your PC](your-pc.md)

### Does it run with 16 GB of VRAM or less?

The nodes compute a clip in pieces if it does not fit. An RTX 4090 limited to 8, 12 and 16 GB, with 32 GB of RAM, made 5 seconds at 640×368 in about 2 min 30 s each time, in 6 steps. An RTX 5090 limited to 12 GB, with only 16 GB of RAM and a slower SSD, took 3 min 57 s. We have no real card of this size: start with 3 seconds and [tell us what happens](https://github.com/mamad8c/ComfyUI-MAGI2-Mamad/issues). [Smaller cards](your-pc.md#a-card-with-less-than-20-gb)

### Does the model have to fit in VRAM or RAM?

No, the nodes read what each step needs from the SSD. The clip's own data can wait in RAM. 32 GB of RAM is enough, 24 GB also worked, and 16 GB for 5 seconds at 640×368. With more RAM, less is read. [How it works](reference/how-it-works.md#one-step)

### Why is part of my card's memory free?

On purpose: 1 GB stays free for the screen and other programs (`keep_free_gb`), and more is needed only at the peak of a step. While the prompt is encoded, about 1 GB is in use. More memory in use would not make a clip faster that waits for the SSD. The [report](reference/report.md) shows what the card held and how long it waited.

### What do I gain with 128 GB of RAM or more?

Less is read from the SSD. With the defaults, a step needs 92 GB of experts, so about 110 GB of RAM are enough, and the nodes take no more by themselves. More RAM helps with more bits: `quality` *best* needs 130 GB per step, `min_bits` 4 needs 232 GB. The nodes then take more, if it is free. This is calculated: our times go up to 84 GB of RAM. [Settings](reference/settings.md#magi-2-home-load-model)

### How fast must my SSD be? Does it suffer?

We tested 3.5 to 13 GB/s; the faster it is, the shorter the wait, because every step reads about 80 to 90 GB. The same RTX 5090 took 2 min 11 s with 11.4 GB/s and 6 min 56 s with 3.5 GB/s. The nodes only read the model file, they never write to it. Reading at full speed for minutes makes an SSD warm; we have not measured how warm. If the GB/s in the log fall during a clip, a heat sink or more air helps. [A slow SSD](your-pc.md#a-slow-ssd)

### The card runs out of memory. What can I do?

The nodes repeat the step with less on the card. If the clip still stops, close other programs that use the card, or make it smaller or shorter. 25 frames per second need more memory than 12.5. [Troubleshooting](troubleshooting.md#the-card)

### Does it run on Windows, AMD, Intel or a Mac?

Windows: yes, as far as we know. We have no Windows PC, but on a user's, every part of [our check](your-pc.md#windows) passed. It takes about 10 minutes and needs no model files. We have no times of whole clips from Windows yet: [send us yours](https://github.com/mamad8c/ComfyUI-MAGI2-Mamad/issues). AMD, Intel and Mac do not work: our kernels are made for NVIDIA cards.

## Files

### Which file do I download, and how much disk space do I need?

`magi2_1-2-4bit.safetensors`, 318 GB, for every card; with the other three files, keep 340 GB free. If the download breaks off, run the same command again. [The commands](../README.md#your-first-clip)

### Is there a smaller version? Can I use Alissonerdx's files?

Yes to both: the smallest file that runs with our nodes is Alissonerdx's QTIP Mix, 113 GB, then their QTIP file, 137 GB. Their 4-bit file, 275 GB, runs too, also as a folder with parts. Ours is larger on the disk, but reads less per step. [Which weights?](weights.md)

### Which LoRA loader do I use, and which file?

*MAGI-2 Home Load LoRA*, between *Load Model* and the sampler. Alissonerdx's v3 exists twice under the same name: 184 MB with all layers, which we used with `skip_layers` at `0,1`, and 113 MB without layers 0, 1, 38 and 39. Subfolders of `models/loras` work too. The LoRA is added while the clip is made, so the weights file stays as it is. With 8 steps or more, `first_step` can [start it later](workflows/lora-6-steps.md#start-the-lora-later). [Download](workflows/lora-6-steps.md#steps)

### Does your file work in other nodes?

No, only our nodes can read `magi2_1-2-4bit.safetensors`. The other way round it works: our nodes also read Alissonerdx's files. [Which weights?](weights.md)

### Why is the model so big if only a part of it is active?

A token uses only 8 of the 256 experts of a head, but other tokens use others. When we removed 64 of each 256, the clip showed another person and another movement. [How it works](reference/how-it-works.md#the-model)

## Prompts, pictures and sound

### Do I have to rewrite my prompt?

The nodes do not rewrite it, so write it in detail: what happens, one thing after the other, then what the camera does and what one hears. Put speech in quotation marks. [The prompt](workflows/text-to-video.md#the-prompt)

### Can I start from a picture, or show it a person?

Yes. A clip that starts with your picture works. Ending on one is experimental: 2 of our 5 test clips came out right, so make several seeds. A person or a movement to follow is experimental: with a picture, four of five test clips had a hard cut. Several reference pictures cost much time; `image_scale` at 0.5 saves most of it: 4 min 18 s instead of 7 min 34 s for two clips with 8 pictures. [Start or end with your picture](workflows/first-picture.md), [References](workflows/references.md)

### Can I leave out the picture nodes?

Yes: select *Load Image* and press Ctrl+B. Without a first or last picture, or without your sound, the clip is made from the rest. For a reference, press Ctrl+B on its *Reference* node instead. If no reference is left, also on *Encode References*.

### Can I give it a character sheet or a storyboard?

You can try them as reference pictures, but we have tested neither. [References](workflows/references.md)

### Can I use my own voice or music?

Yes. Your sound is kept, and the model makes a video with it. [A video for your sound](workflows/your-sound.md)

### Does it work with *KSampler*, LoRAs and other MAGI-2 nodes?

Yes, with ComfyUI's *KSampler* and *SamplerCustomAdvanced*, with LoRAs made for MAGI-2, and with the prompts and references of Alissonerdx's and mesmerlord's nodes. [KSampler](workflows/comfyui-samplers.md), [LoRAs](workflows/lora-6-steps.md#other-loras), [other nodes](workflows/other-packs.md)

### Do files for the MAGI-2 preview work?

No, neither its weights nor its LoRAs: the preview is another model. With such a LoRA, the nodes stop with a message, or leave out what does not fit. [Other LoRAs](workflows/lora-6-steps.md#other-loras)

## Licence

### Can I use it commercially?

No, the weights and the nodes are for non-commercial use only. For the videos that you make, read the [licence](../README.md#licence).
