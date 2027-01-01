# Music or a voice under a clip

*Mix Sound* adds music, noises or a voice to a finished clip, from any program. Music gets quieter by itself while somebody speaks. It needs no card.

**In *Templates*:** *MAGI-2 Music or a voice under a clip*, or the file `magi2_home_mix_sound.json`

## Steps

1. Choose your clip in *Load Video* and the sound in *Load Audio*.
2. Set `added_is` to *music*, *noises* or *voice*.
3. Press Run.

**Straight after a MAGI-2 clip:** connect `audio` of *Decode* to `video` of *Mix Sound*, and its output `audio` to *Create Video*.

## What it does by itself

- **Music** lies under the voices, 10 dB lower while somebody speaks, and comes back softly. It fades in and out. If it is shorter than the clip, it starts again where it sounds most like its beginning, so the beat goes on.
- **Noises**, for example from another model, become as loud as the clip's own where nobody speaks.
- **A voice** is in front. The clip gets quieter under it.
- **The whole** gets -14 LUFS, as on YouTube and most websites, with peaks below -1 dB.

## Settings that matter

| Setting | What to do |
|---|---|
| `volume_db` | Added sound too quiet: 3 or 6. Too loud: -3 |
| `lower_under_voice` | 10 is for music. For noises that should stay almost as loud: 4. If words are hard to understand: 15 |
| `start`, advanced | Second of the clip at which the added sound begins |
| `keep_from_clip`, advanced | *nothing* replaces the clip's own sound. *only the speech* keeps its voices and takes out its noises in the pauses |
| `loudness`, advanced | 0 if the clip should keep its own loudness |

[All settings](../reference/settings.md#magi-2-home-mix-sound)

## Good to know

- **The music gets quieter although nobody speaks.** Singing, creaking doors and engines that rev can be taken for speech. Set `lower_under_voice` to 0. The line under the node says when somebody speaks.
- **The music doesn't get quieter under a whisper.** Whispering is not recognized. Set `volume_db` to -6.
- **Words of the clip are missing.** *only the speech* took them for noises. Set `keep_from_clip` to *all*.
