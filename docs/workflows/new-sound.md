# New sound for a video

*MAGI-2 Home New Sound* makes speech and noises for any video, also a silent one. The pictures stay as they are. The old sound is not used.

## Steps

1. Connect *Load Video* to `video` of *New Sound* and to *Get Video Components*.
2. Connect *Load Model* to `model`, *Text Encode* to `positive`, and *Load VAE* with `wan2.2_vae.safetensors` to `vae`.
3. In *Text Encode*, describe what one sees and hears. Write spoken words in quotation marks, and say who speaks:

   > A woman sets a cup on the table with a light clink. She says: "Here you go." Rain taps quietly on the window behind her.

4. Connect `audio` of *New Sound*, and `images` and `fps` of *Get Video Components*, to *Create Video*, and that to *Save Video*. To listen first, use *Preview Audio*.
5. Press Run.

**Straight after a MAGI-2 clip:** connect `images` and `fps` of *Decode* instead of a video.

**A voice of your choice:** connect a [reference](references.md#a-voice) to *Text Encode* and *Encode References*, and its `ref_latents` to *New Sound*.

## Settings that matter

| Setting | What to do |
|---|---|
| `steps` | 16 |
| `seed` | Another number gives another sound |
| `model_fps`, advanced | 25 for fast action. Takes longer |
| `longest_side`, advanced | Lower it if a long clip needs too much memory |

[Several prompts](several-clips.md) give one track each, to choose from. [All settings](../reference/settings.md#magi-2-home-new-sound)

## Problems

- **Words or impacts come too early or late.** Try another seed, or describe fewer events.
- **The sound drifts in a video from a phone.** Convert it to a constant frame rate first.
