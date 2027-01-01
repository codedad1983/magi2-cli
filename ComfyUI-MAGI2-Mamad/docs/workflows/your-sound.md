# A video for your sound

The model makes the pictures for your speech, music or noises. The clip keeps your sound, unchanged.

**In *Templates*:** *MAGI-2 Video for your sound*, or the file `magi2_home_guide_audio.json`

## Steps

1. Choose the sound in *Load Audio*.
2. In the prompt, say what happens and what one hears: who speaks and what they say, or what makes the noise.
3. Set `seconds` in *Empty Latent* to the length of the sound. The end of a longer sound is not used. After a shorter one, the model makes the sound itself.
4. Press Run.

For the voice from your sound, but with other words, see [A voice](references.md#a-voice).

## With your picture

A person in your picture speaks or sings your sound, in 8 steps with [Alissonerdx's LoRA](lora-8-steps.md).

**In *Templates*:** *MAGI-2 Your picture speaks your sound*, or the file `magi2_home_first_frame_guide_audio.json`

1. In *Load Image*, choose the person, seen from the front. The clip takes the shape of the picture.
2. Choose the sound in *Load Audio*, and set `seconds` to its length.
3. In the prompt, write the words that one hears. Press Run.

For a speech, [Talk](talk.md) sets the length by itself, writes the prompt and cuts a long recording at its pauses.

## Time

As for [text to video](text-to-video.md#time).

## Problems

**The sound is a little changed.** You then hear it as the model's decoder makes it. This happens

- with *VAE Decode Audio* or the decoder of another pack. Use *MAGI-2 Home Decode*;
- after *Load Latent*, with a clip saved by version 2.5.0 or older;
- if another node between *Empty Latent* and *Decode* passes on only the latent;
- if you sample again and the sound changes too, or a second sampler goes on from leftover noise.

The sound keeps its sample rate, or gets 44.1 kHz if an MP4 can't hold it. More than two channels become stereo.
