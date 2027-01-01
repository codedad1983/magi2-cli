# Storyboard: the pictures first, then the clips

Experimental. See still pictures of every scene first, change what you don't like, then make the clips: each begins with its still. By calculation, all stills together take about as long as one clip.

**In *Templates*:** *MAGI-2 A film, its pictures first*, or the file `magi2_home_storyboard.json`

In a workflow of your own: switch on `stills_first` in *Scenes*.

## Steps

1. In *Scenes*, write one box for each scene, how the people look into `people`, and what is the same in every scene into `every_scene`. Or let *Idea* write [all scenes from one sentence](idea.md#a-film-from-one-sentence).
2. Press Run. *Scenes* shows beforehand how many stills it makes and how long they take on your PC. *Save Scene* then shows them side by side with their numbers, and *Scenes* shows each one below its scene.
3. Change what you don't like, below each scene:

   | | |
   |---|---|
   | A click on a still | This one begins the scene. Without a click, the newest one does |
   | *Make more stills* | At least four more, in a Run of their own |
   | *Use my picture…* | A picture of your own begins the scene |

   A new text gets a new still with the next Run. The others stay.
4. Press Run once for each scene. For all of them without stopping, set `run` to *all scenes* first.

## What is different from other scenes

Every scene begins with its still, as a new shot. It sees and hears nothing of the scene before. So describe people and their voices in `people`, the place in `every_scene`, or connect [references](references.md): they count for the stills and for the clips.

A scene that should go on where the last one ends gets the line `still: no` above its text. No still is made for it.

`together` doesn't join a scene that has a still to the one before.

## For one scene

These lines stand above its text. The buttons write them for you.

| Line | What it does |
|---|---|
| `still: 7` | Begins with still 7. Without a line, the newest one counts |
| `still: beach.png` | Begins with this picture from ComfyUI's `input` folder. Works with `stills_first` off too |
| `still: no` | No still: goes on where the scene before ends |

## Settings

| Setting | What it does |
|---|---|
| `run`: *still again* | At least four more stills for the scene in `scene`. 0: new ones for all scenes |
| `stills_each`, advanced | How many stills of each scene, to choose from. They share the reading from the SSD |
| `still_words`, advanced | Stands before the text of each still. Empty: the text of the scene alone |
| `width`, `height` | Stills and clips have the same size. A larger film, or one of another shape, needs new stills |
| `first_frame` | The picture of scene 1. No still is made for it |

Steps, LoRAs and *Attention* are those of the clips.

## Files

`output/magi2_scenes/NAME/stills`, as PNG with the workflow inside. None is ever replaced.

## Without a browser

Send `workflows/api/magi2_home_storyboard_api.json` to ComfyUI: the first time it makes the stills, then one scene each time. With `run` at `all scenes`, it still stops after the stills, so that you can look at them. Send it once more for the clips.
