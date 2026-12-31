# Decide how the camera moves

Choose a picture and a move, such as push in, orbit or crane. *Camera Move* makes a rough video of it, and the clip follows its camera. **Experimental:** make several seeds and keep the best.

![One picture of a woman on a pier, moved four ways: push in, pull back, slide right, crane up](../../samples/camera_move.webp)

*Four rough videos from one picture. The clip is meant to take their camera, not their look.*

**In *Templates*:** *MAGI-2 Decide how the camera moves*, or the file `magi2_home_camera_move.json`

## Steps

1. Choose the picture in *Your picture*. The clip starts with it.
2. In *Camera Move*, click a move. Its symbol shows what it does.
3. Write what happens. The words for the camera are put in for you.
4. Press *Show the rough video*. The move appears in the node after a few seconds.
5. Press Run.

## The moves

| Move | What the camera does |
|---|---|
| *push in*, *pull back* | travels forward or backward |
| *slide left*, *slide right* | travels to the side |
| *crane up*, *crane down* | rises or sinks |
| *orbit left*, *orbit right* | travels around what stands in the middle |
| *pan left*, *pan right*, *tilt up*, *tilt down* | turns on the spot |
| *handheld* | stays in place, held by a hand |
| *still* | does not move |

## Settings that matter

| Setting | What to do |
|---|---|
| `distance` | How far. 1 is a calm move; for pan and orbit, a turn of 20 degrees |
| `easing` | *soft start and end*, or *steady* for the same speed from the first to the last frame |
| The node *Seconds* | The length of the clip and of the rough video |
| `move_seconds`, advanced | Shorter than the clip: a faster move, and then the camera stays still |
| `handheld`, advanced | Adds the small movements of a hand to any move |
| `picture_is`, advanced | *at the end*: the camera arrives at your picture. Connect the picture to `last_frame` of *Empty Latent* instead of `first_frame` |

[All settings](../reference/settings.md#magi-2-home-camera-move)

## With a depth picture

When a camera travels, near things pass by faster than far ones. For this, *Camera Move* has to know what is near.

| | Without `depth` | With `depth` |
|---|---|---|
| How it knows | It guesses: the lower part of the picture is ground that comes closer, the middle stands halfway | Any depth node, such as Depth Anything, connected to `depth` |
| Works well for | *push in*, *pull back*, *pan*, *tilt*, *handheld*, small moves of any kind | every move |
| Can't do | People and trees do not come off their background. In a wide *orbit* or *slide*, they lean | See behind things: what was hidden is filled softly |

If near and far are swapped, set `depth_colors` to *black is near*.

## In your own workflow

Connect `rough_video` to `ref_1` of [*References*](references.md), choose *camera and cuts* under `take`, and connect `prompt` to *Text Encode*. People, places and voices follow as `ref_2`, `ref_3` and so on.

For a camera with cuts, or people who move in it, use [a rough 3D scene](rough-scene.md).

## Problems

- **The edges of the clip are blurred.** The camera went far out of the picture. Lower `distance`.
- **Nobody moves.** Say in the prompt what each person does.
