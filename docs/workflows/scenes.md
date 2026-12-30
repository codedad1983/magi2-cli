# Several scenes

Write several scenes. Each one goes on where the last one ends, with its movement, light and voice. You look at each, make a bad one again, and get one clip.

Experimental: fine textures come out a little sharper from scene to scene.

**File:** `magi2_home_scenes.json`

## Steps

1. In *Scenes*, write what happens. A line `---` begins the next scene. Name the people as they look, in every scene.
2. Give the clip a `name`.
3. Press Run. *Save Scene* shows the clip so far.
4. Good: press Run for the next scene. Bad: set `run` to *scene again* and press Run. It gets another seed.
5. Go on with *next scene*, or let *all scenes* make the rest without stopping.

After a restart it goes on where it was. If you change the text of a scene, that scene and the ones after it are made again.

## Settings that matter

All in *Scenes*.

| Setting | What to do |
|---|---|
| `scene` | Which one *scene again* makes. 0: the last one |
| `width`, `height` | The size of all scenes |
| `seconds` | The length of a scene that has none of its own |
| `every_scene`, advanced | Stands before every scene, for example how the people look |
| `first_frame` | The first scene starts with this picture |
| `together` | 0 makes every scene by itself. 10 makes neighbours of up to 10 seconds in all in one pass: no join between them, but *scene again* makes all of them again. Finished scenes stay as they are |

## For one scene

Write these above its text, each on its own line:

| Line | What it does |
|---|---|
| `seconds: 8` | Its length |
| `seed: 7` | Its seed |
| `take: 1` | Uses this earlier take. Its number is in the file name |
| `cut: yes` | A new place: nothing goes on from the scene before. With `together`: a new shot in the same clip |
| `memory: 8` | How many seconds of the clip before the model sees at half size |
| `overlap: 1` | How many it sees at full size |

References, LoRAs, *Small Steps* and *Attention* work as in other workflows.

## Time

On an RTX 5090 at 640×368, from Run to the finished MP4:

| Scenes of 3 seconds | Time |
|---|---|
| 2 | 3 min 37 s |
| 3 | 4 min 35 s |

## Example

![A woman walks her dog along a harbour wall, crouches beside it, then runs laughing towards the camera](../../samples/harbour_scenes.webp)

The three scenes of the workflow, at 640×368.

## Files

Everything lies in `output/magi2_scenes/NAME`: the finished clips, and in `scenes` every take with its sound and latents. No take is ever replaced.

## Without a browser

Send `workflows/api/magi2_home_scenes_api.json` to ComfyUI once for each scene, or once with `run` at `all scenes`.

## Problems

- **A new LoRA or other steps change nothing.** Finished scenes stay. Use *scene again*, or another `name`.
- **The person does the same thing again.** Write only what comes next.
