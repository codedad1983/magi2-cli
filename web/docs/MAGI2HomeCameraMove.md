Experimental. You decide how the camera moves: a picture and a move become a rough video, and the clip follows its camera. Example: `magi2_home_camera_move.json`.

Connect `rough_video` to `ref_1` of *References* with `take` on *camera and cuts*, and `prompt` to *Text Encode*. Connect the picture to `first_frame` of *Empty Latent* too. *Show the rough video* makes only this video, in a few seconds.

- **`picture`** (wire): the first moment of the clip
- **`depth`** (wire): a depth picture from any depth node. Near things then move more than far ones, as they really stand. Without it, the depth is guessed
- **`move`** (default push in): click on a symbol, or choose from the menu. push, pull, slide, crane: the camera travels. pan, tilt: it turns on the spot. orbit: it circles around what stands in the middle
- **`distance`** (default 1): how far. For pan and orbit, 1 is a turn of 20 degrees, for tilt 14. For handheld: how much it shakes
- **`seconds`** (default 5): the length of your clip, as in *Empty Latent*
- **`easing`** (default soft start and end): how the speed changes. steady: the same from the first to the last frame
- **`prompt`**: what happens in the clip. The words for the camera are put in before the sounds
- **`move_seconds`** (advanced, default 0): how long the move takes. Shorter is faster, and the camera then stays still. 0: until the end
- **`wait_seconds`** (advanced, default 0): for how long the camera stays still before it moves
- **`handheld`** (advanced, default 0): adds the small movements of a hand to any move
- **`handheld_seed`** (advanced, default 0): another number gives other small movements
- **`picture_is`** (advanced, default at the start): when the clip shows your picture. at the end: the camera arrives at it. Connect it to `last_frame` then
- **`parallax`** (advanced, default 1): how much more near things move than far ones. 0: as if the picture were flat
- **`depth_colors`** (advanced, default white is near): bright parts of the depth picture are close to the camera. black is near: the other way round
- **`camera_words`** (advanced, default on): puts the words for the camera into the prompt
- **`width`**, **`height`** (advanced, default 0): only for a clip of another shape than your picture. 0: the shape of the picture
- **`fps`** (advanced, default 12.5): frames per second of the rough video
