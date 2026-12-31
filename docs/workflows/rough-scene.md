# A rough 3D scene becomes a film

**Experimental:** your 3D video of grey figures is meant to give the camera, the cuts and the movements. Your pictures give the people, their clothes and the place. Make several seeds and keep the best.

**In *Templates*:** *MAGI-2 A rough 3D scene becomes a film*, or the file `magi2_home_rough_scene.json`

No 3D scene, only a camera move in mind? [Camera Move](camera-move.md) makes the rough video from one picture.

## Steps

1. In *Rough scene*, choose your video, 2 to 30 seconds long. To try it, use [`samples/rough_scene.mp4`](../../samples/rough_scene.mp4).
2. In *Picture 1* to *Picture 3*, choose two people and a place. For more, up to 8, select a picture and press Ctrl+B.
3. In *References*, choose under `take` what each one gives. Each choice puts a line in front of your prompt.
4. In the prompt, say who is who: "The white figure of ref_1 is the woman from ref_2." Then write what happens in each shot, and "Cut to shot 2" where your video cuts.
5. In *Empty Latent*, set `seconds` to the length of your video. Press Run.

## The rough video

- Give each figure its own grey, so that the prompt can name it.
- Boxes are enough. Heads, arms and legs show where somebody looks and what they do.
- Stiff figures make stiff people. Set `take` to *camera and cuts* and describe the movements in the prompt.

## What `take` offers

| Choice | The clip takes |
|---|---|
| *camera, cuts and movement* | everything but the look: for a rough 3D scene |
| *camera and cuts* | framing, camera movement, cuts |
| *movement* | how a body moves |
| *person*, *clothes*, *thing*, *place* | what the picture shows, without the rest |
| *look* | style, colors, light |
| *voice* | the sound of a voice |
| *as written* | what your own prompt says |
