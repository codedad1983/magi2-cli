Experimental. You decide how the camera moves: choose a move for a picture, or for a finished clip. Example: `magi2_home_camera_move.json`.

Connect `latent` to the sampler, in place of *Empty Latent*, and `prompt` to *Text Encode*. *Show the rough video* makes only the rough video of the move, in a few seconds.

- **`picture`** (wire): the first moment of the clip. Or a finished clip from *Load Video*, which then gets another camera
- **`vae`** (wire): the Wan 2.2 VAE. The output `latent` needs it
- **`depth`** (wire): a depth picture from any depth node. Near things then move more than far ones, as they really stand. Without it, the depth is guessed
- **`move`** (default push in): click on a symbol, or choose from the menu. push, pull, slide, crane: the camera travels. pan, tilt: it turns on the spot. orbit: it circles around what stands in the middle
- **`distance`** (default 1): how far. For pan and orbit, 1 is a turn of 20 degrees, for tilt 14. For handheld: how much it shakes
- **`seconds`** (default 5): the length of the clip. A finished clip that is longer ends there
- **`easing`** (default soft start and end): how the speed changes. steady: the same from the first to the last frame
- **`prompt`**: what happens in the clip. The words for the camera are put in before the sounds
- **`move_seconds`** (advanced, default 0): how long the move takes. Shorter is faster, and the camera then stays still. 0: until the end
- **`wait_seconds`** (advanced, default 0): for how long the camera stays still before it moves
- **`handheld`** (advanced, default 0): adds the small movements of a hand to any move
- **`handheld_seed`** (advanced, default 0): another number gives other small movements
- **`strength`** (advanced, default 0.85): how much is made new. 0.8: follows the camera more exactly. 0.9: more life, less camera. For a finished clip: 0.75
- **`sound`** (advanced, default keep): for a finished clip. keep: its own sound, unchanged. new: made from the prompt
- **`picture_is`** (advanced, default at the start): when the clip shows your picture as it is. at the end: the camera arrives at it
- **`parallax`** (advanced, default 1): how much more near things move than far ones. 0: as if the picture were flat
- **`depth_colors`** (advanced, default white is near): bright parts of the depth picture are close to the camera. black is near: the other way round
- **`camera_words`** (advanced, default on): puts the words for the camera into the prompt
- **`width`**, **`height`** (advanced, default 0): the size of the clip. 0: the shape of your picture, with at most as many pixels as 896×512. A finished clip keeps its size
- **`fps`** (advanced, default 12.5): frames per second of the clip
