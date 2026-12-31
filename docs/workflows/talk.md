# Talk

Experimental. The person in your picture speaks: your recording, or words you type. A long recording is cut at its pauses into scenes, and the clip has it unchanged.

**In *Templates*:** *MAGI-2 Talk, from a picture and a voice*, or the file `magi2_home_talk.json`

Use other people's faces and voices only with their permission.

## Steps

1. *The person*: a picture of the person, seen from the front.
2. *The recording*: one person who speaks, without music.
3. In *Talk*, type what is said in the recording, and choose how the person speaks in `manner`.
4. Press Run. The clip grows scene by scene in *Save Scene*.

*Talk* sets the length, the size and the prompt.

## With or without a recording

| You have | What to do | What you hear |
|---|---|---|
| A recording | Nothing more | The recording, unchanged |
| Only words | Select *Load Audio* and press Ctrl+B | The words, in a voice of the model's own |
| A voice and other words | Set `recording` to *only use its voice* | Your words, in this voice |

Without typed words, a recording works too. With them, the lips follow better.

## Settings that matter

All in *Talk*.

| Setting | What it does |
|---|---|
| `manner` | Face and gestures: calm, friendly, excited, serious, sad, angry, whispering. Without a recording to play, the voice too |
| `size` | About how large the clip gets, in the shape of your picture |
| `person`, advanced | Who speaks, if there are several people in the picture: *The woman with the red scarf* |
| `more`, advanced | What else happens, in every scene |
| `longest_scene`, advanced | 15: a longer recording is cut into scenes of at most 15 seconds. Lower needs less of the card's memory |
| `words_per_second`, advanced | Without a recording to play: how fast the person speaks. 0: by `manner` |

## Good to know

- A cut always falls into a pause, never into a word. If somebody speaks longer than `longest_scene` without a pause, that scene gets longer.
- Your words are shared out among the scenes by the length of the speech. To do it yourself, put a line `---` between two scenes, as often as the recording is cut. Beside *Talk* stands how many scenes there are.
- Every scene goes on from the last picture of the one before. If a scene is bad, set `run` in *Scenes* to *scene again* and `scene` to its number.
- For the next clip, change `name` in *Scenes*. Everything lies in `output/magi2_scenes/NAME`.

For music and noises, see [A video for your sound](your-sound.md).
