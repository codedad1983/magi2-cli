# Decide how the camera moves

Choose a picture and a move, such as push in, orbit or crane. The clip starts with your picture, and its camera makes this move. **Experimental.**

[![The camera comes closer to a woman in a yellow raincoat, who walks her dog on a harbour wall and looks around](../../samples/camera_move.webp)](../../samples/camera_move.mp4)

*One picture and the move “push in”. 640×368, 5 s, 8 steps. Click for the clip with sound.*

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
| `seconds` | The length of the clip |
| `strength`, advanced | 0.85 is the default. 0.8: follows the camera more exactly. 0.9: more life, less camera |
| `move_seconds`, advanced | Shorter than the clip: a faster move, and then the camera stays still |
| `handheld`, advanced | Adds the small movements of a hand to any move |
| `picture_is`, advanced | *at the end*: the camera arrives at your picture |
| `width`, `height`, advanced | Your own size. At 0, the clip has the shape of your picture and at most as many pixels as 896×512 |

[All settings](../reference/settings.md#magi-2-home-camera-move)

## With a depth picture

When a camera travels, near things pass by faster than far ones. For this, *Camera Move* has to know what is near.

| | Without `depth` | With `depth` |
|---|---|---|
| How it knows | It guesses: the lower part of the picture is ground that comes closer, the middle stands halfway | Any depth node, such as Depth Anything, connected to `depth` |
| Works well for | *push in*, *pull back*, *pan*, *tilt*, *handheld*, small moves of any kind | every move |
| What to expect | People and trees do not come off their background. In a wide *orbit* or *slide*, they lean | MAGI-2 paints what was hidden behind things |

If near and far are swapped, set `depth_colors` to *black is near*.

## Another camera for a finished clip

Connect *Load Video* to `picture`, set `strength` to 0.75 and describe the clip in the prompt. It keeps its length and its sound.

## In your own workflow

*Camera Move* takes the place of *Empty Latent*: connect *Load VAE* to `vae`, `latent` to the sampler and `prompt` to *Text Encode*. Leave `denoise` in the sampler at 1.

For a camera with cuts, or people who move in it, use [a rough 3D scene](rough-scene.md).

## Problems

- **The camera hardly moves.** Set `strength` to 0.8, or raise `distance`.
- **Nobody moves.** Say in the prompt what each person does.
- **People stand still as in a photo.** Your workflow is from before 2.9.5. Open the example from *Templates* again.
