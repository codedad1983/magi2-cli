Experimental. The person in your picture speaks your recording, or words you type. A long recording is cut at its pauses into scenes. Example: `magi2_home_talk.json`.

Use other people's faces and voices only with their permission.

- **`picture`** (wire): the person, seen from the front. The clip takes the shape of this picture
- **`audio`** (wire): a recording of one person who speaks, without music. Not connected: the model speaks your words with a voice of its own
- **`words`**: with a recording, what is said in it. Without one, what the person should say. A line `---` begins the next scene
- **`manner`** (default natural): how the person speaks: face, gestures and, without a recording to play, the voice
- **`size`** (default 896 x 512): about how large the clip gets, in the shape of your picture
- **`recording`** (default play the recording)
  - play the recording: the clip has this sound, unchanged
  - only use its voice: the voice says the words you typed
- **`person`** (advanced): who speaks, if there are several people in the picture
- **`more`** (advanced): what else happens, added to the prompt of every scene
- **`longest_scene`** (advanced, default 15): a longer recording is cut at its pauses into scenes of at most this many seconds. Lower needs less of the card's memory. Without a pause, a scene gets longer
- **`words_per_second`** (advanced, default 0): without a recording to play, how fast the person speaks. 0: 1.8 to 2.9, by `manner`

Connect `scenes`, `guide_audio`, `width` and `height` to *Scenes*, and the picture to its `first_frame`. `references` goes to *Text Encode* and `ref_latents` to the sampler: both are only used with *only use its voice*.
