# Several scenes

Write several scenes. Each one goes on where the last one ends, with its movement, light and voice. You look at each, make a bad one again, and get one clip. Several short scenes can also be made in one Run, without a join: `together`.

Experimental: fine textures come out a little sharper from scene to scene.

**In *Templates*:** *MAGI-2 Several scenes in a row*, or the file `magi2_home_scenes.json`

## Steps

1. In *Scenes*, write what happens, one box for each scene. How the people look goes into `people`, and what is the same in every scene into `every_scene`. Or let *Idea* write [all scenes from one sentence](idea.md#a-film-from-one-sentence).
2. Give the clip a `name`.
3. Press Run. *Save Scene* shows the clip so far.
4. Good: press Run for the next scene. Bad: set `run` to *scene again* and press Run. It gets another seed, and `run` goes back to *next scene*. Scenes made in one Run are made again together. A take that you ended with *Take it now* is made in full by *scene again*, with the same seed.
5. To make the rest without stopping, set `run` to *all scenes*.

Above the scenes stands what the next Run makes. Beside each scene stands how far it is, finished, running, next or will be made again, and whose look it gets from `people`.

After a restart it goes on where it was. If you change the text of a scene, that scene, those made in one Run with it and the ones after it are made again.

## In your own workflow

Add *Scenes* and press *Connect* in the node. It connects the prompt, the sampler and *Save Scene*, and your prompt so far becomes the first scene.

## Settings that matter

All in *Scenes*.

| Setting | What to do |
|---|---|
| `scene` | Which one *scene again* makes. 0: the last one |
| `width`, `height` | The size of all scenes |
| `seconds` | The length of a scene that has none of its own |
| `every_scene` | Stands before every scene: the place, the light, the style |
| `people` | Who and what comes back, one line each: `woman: about sixty, short grey hair`. Each scene gets only the lines of those that it names, so that nobody appears where they don't belong. So write *the woman*, not *she*. Two names for one: `woman, nurse: about sixty`. For your own pictures from [References](references.md): `ref_1 named [Anna]: her face and hair`, and the scenes say *Anna* |
| `first_frame` | The first scene starts with this picture |
| `guide_audio` | One sound for the whole clip, unchanged: every scene gets its part. For a speech, take [Talk](talk.md) |
| `stills_first` | Makes stills of every scene, before the clips: [Storyboard](storyboard.md) |
| `together` | How many seconds of the film one Run makes. 0: one scene. 10: as many scenes as fit into 10 seconds, if your PC has room for that; the others come with the next Run. There is no join between them, and the weights are read only once for all, which helps with a slow SSD. Another number is used as you type it. Finished scenes stay as they are |

## For one scene

Set its seconds above its box. Switch *New shot* on for every scene that begins with another view, place or time: it gets no pictures from the scene before, so its colours stay clean. People come from `people` or your reference pictures. The other settings go into the box, above the text, each on its own line. *As one text* shows all scenes in one box, with a line `---` between two, for example to paste them.

| Line | What it does |
|---|---|
| `seconds: 8` | Its length |
| `seed: 7` | Its seed |
| `take: 1` | Uses this earlier take. Its number is in the file name |
| `cut: yes` | The same as *New shot*: nothing goes on from the scene before. With `together`: a new shot in the same clip |
| `still: beach.png` | Begins with this picture from ComfyUI's `input` folder, as a new shot |
| `memory: 5` | How many seconds of the clip before the model also sees at half size. For things that come back after a while. Without this line, it only hears those 5 seconds, so that a voice changes less |
| `overlap: 2` | How many it sees at full size, 1 without this line |
| `ending: yes` | The film ends here: the last sound dies away, 0.24 s longer |

References, LoRAs, *Small Steps* and *Attention* work as in other workflows.

## Time

On an RTX 5090 at 640×368, every scene by itself, from Run to the finished MP4:

| Scenes of 3 seconds | Time |
|---|---|
| 2 | 3 min 37 s |
| 3 | 4 min 35 s |

## Example

![A woman walks her dog along a harbour wall, crouches beside it, then runs laughing towards the camera](../../samples/harbour_scenes.webp)

The three scenes of the workflow, at 640×368.

![The same three scenes on another harbour wall: she walks, crouches beside the dog, runs towards the camera](../../samples/harbour_together.webp)

The same scenes with `together` at 10: one pass, no join. [Clip](../../samples/harbour.mp4), 2 min 28 s on an RTX 5090 with the QTIP Mix.

## Files

Everything lies in `output/magi2_scenes/NAME`: the finished clips, and in `scenes` every take with its sound and latents. No take is ever replaced.

## Without a browser

Send `workflows/api/magi2_home_scenes_api.json` to ComfyUI once for each scene, or once with `run` at `all scenes`.

## Problems

- **A new LoRA or other steps change nothing.** Finished scenes stay. Use *scene again*, or another `name`.
- **Coloured specks or too strong colours in a scene.** It begins with another view than the one before ended with. Switch *New shot* on, then *scene again*.
- **Two views lie over each other.** Give every camera view a scene or a `SHOT` line of its own.
- **A scene begins with another shot.** *Save Scene* says so. *scene again* makes it with another seed.
- **The person does the same thing again.** Write only what comes next.
