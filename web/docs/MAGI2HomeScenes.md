Several scenes, one after the other. Each goes on where the last one ends. Every Run makes the next one.

- **`scenes`**: one box for each scene, with its seconds and how far it is. *As one text* shows them all in one box, with a line `---` between two. Above its text, a scene can have its own `seconds: 8`, `seed: 7`, `take: 1`, `cut: yes`, `memory: 8` or `overlap: 1`
- **`name`**: the folder in `output/magi2_scenes`. Another name begins a new clip
- **`run`**: *next scene*: the first one that is missing or outdated. *scene again*: another take with another seed, then it goes back to *next scene*. *all scenes*: all that are missing, without stopping
- **`scene`** (default 0): which one *scene again* makes. 0: the last one
- **`width`, `height`** (default 896×512): the size of all scenes
- **`seconds`** (default 5): the length of a scene that has none of its own
- **`vae`** (wire): the Wan 2.2 VAE
- **`first_frame`** (wire): the first scene starts with this picture
- **`every_scene`** (advanced): stands before the text of every scene
- **`first_seed`** (advanced, default 42): the second scene gets the next one, and so on
- **`fps`** (advanced, default 12.5): frames per second
- **`memory_seconds`** (advanced, default 5): how much of the clip before the model sees at a smaller size
- **`memory_scale`** (advanced, default 0.5): the size at which it sees them
- **`seen_seconds`** (advanced, default 0): how much it sees at full size. 0: only the last picture
- **`memory_noise`** (advanced, default 0.08): a little noise on what it sees, so that brightness and contrast don't climb from scene to scene. 0: none
- **`memory_until`** (advanced, default 0.5): the part of the steps in which the model sees the scene before at the smaller size. 0.5: the first half, which decides movement and light. In all steps (1) it copies texture from the small pictures, and patterns appear
- **`together`** (default 0, every scene by itself): 10: scenes of up to 10 s in all are made in one Run, without a join, as far as it fits your PC. Another number is used as you type it. *scene again* makes all of them again. Finished scenes stay as they are
- **`match_detail`** (advanced, default 1): keeps fine detail as strong as in the scene before, so that no pattern appears where they meet. 0: off

Connect all four outputs: `prompt` to *Text Encode*, `latent` and `seed` to the sampler, `scene` to *Save Scene*.
