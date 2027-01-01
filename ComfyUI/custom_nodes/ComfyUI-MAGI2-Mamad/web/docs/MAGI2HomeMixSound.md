Puts music, noises or a voice under a finished clip. Connect `video` to *Save Video*. Several clips become several videos. Example: `magi2_home_mix_sound.json`.

- **`video`** (wire): the finished clip, from *Load Video* or *Create Video*. Or only its sound: `audio` from *Decode*
- **`add`** (wire): the sound to add, for example from *Load Audio*. Any length and sample rate, mono or stereo
- **`added_is`** (default music)
  - music: lies under the clip's voices, fades in and out
  - noises: as loud as the clip's own noises where nobody speaks
  - voice: is in front, and the clip gets quieter under it
- **`volume_db`** (default 0): volume of the added sound. 0: automatic. 3 is a little louder, -3 a little quieter
- **`lower_under_voice`** (default 10): by how many dB the sound under a voice goes down while somebody speaks. 0: not at all
- **`start`** (advanced, default 0): second of the clip at which the added sound begins
- **`if_shorter`** (advanced, default repeat): if music or noises are shorter than the clip. repeat: they go on without a gap. once: they end softly. A voice is never repeated
- **`fade_in`, `fade_out`** (advanced, default 0.3 and 1.5): seconds in which music comes in, and goes out at the end
- **`keep_from_clip`** (advanced, default all): *only the speech* fades out the clip's own noises in the pauses. *nothing*: only the added sound is heard
- **`loudness`** (advanced, default -14): loudness of the whole in LUFS, as on YouTube and most websites. 0: the clip keeps its own

The line under the node says when somebody speaks and how loud the whole is. Singing, creaking doors and engines that rev can be taken for speech, a whisper not.

H.264 clips keep their pictures bit for bit. Those of other files are coded again, in high quality.
