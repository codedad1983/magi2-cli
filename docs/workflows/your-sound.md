# A video for your sound

The model makes a video for your sound, and *Decode* puts your original sound into it, unchanged.

**File:** `magi2_home_guide_audio.json`

## Steps

1. Choose the sound in *Load Audio*.
2. In the prompt, say what happens and what one hears: who speaks and what they say, or what makes the noise.
3. Set `seconds` to the length of the sound.
4. Press Run.

## Settings that matter

| Setting | Node | What to do |
|---|---|---|
| `seconds` | *Empty Latent* | If the sound is longer, its end is not used. If it is shorter, the model makes the sound after it, and yours fades into it within 0.03 s |
| `width`, `height` | *Empty Latent* | As in [text to video](text-to-video.md#settings-that-matter) |
| `seed` | *Sampler* | Another number gives another picture for the same sound |

## Time

About the same as [text to video](text-to-video.md#time).

## What we saw

A basketball fell through the net with the loud hit in the sound. The letters on the shirt were garbled.

## When the original doesn't come back

You then hear your sound as the model's decoder makes it, a little changed. Except with the first two, the log says so.

- *VAE Decode Audio* and the decoders of other MAGI-2 packs don't know the original. Use *MAGI-2 Home Decode*.
- *Load Latent* with a clip that was saved by version 2.5.0 or older: its file has no original.
- A node between *Empty Latent* and *Decode* keeps only the latent itself.
- You sample again and the sound changes too, or a second sampler goes on from leftover noise.

The sound keeps its sample rate. It becomes 44.1 kHz only if an MP4 can't hold its rate, or if its rate is lower and the model makes the sound after it. More than two channels become stereo.

## What goes wrong most often

- **You want the voice, but other words.** That is another task: give the voice as a [reference](references.md).
