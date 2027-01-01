Makes a film scene by scene. Every Run makes the next scene, which goes on where the last one ends.

- **`scenes`**: one box for each scene, with its seconds, *New shot* if it begins with a cut, how far it is and whose look it gets from `people`. *As one text* shows them all in one box, with a line `---` between two. Above its text, a scene can have its own `seconds: 8`, `seed: 7`, `take: 1`, `cut: yes`, `memory: 8`, `overlap: 1` or `still: 7`
- **`name`**: the folder in `output/magi2_scenes`. Another name begins a new film
- **`run`**: *next scene*: the first one that is missing or outdated. *scene again*: one scene once more, with another seed; the next Runs then make the ones after it again too. Then `run` goes back to *next scene*. *all scenes*: all that are missing, without stopping. *still again*: more still pictures
- **`scene`** (default 0): which one *scene again* or *still again* makes. 0: the last one, or all stills
- **`width`, `height`** (default 896×512): the size of all scenes
- **`seconds`** (default 5): the length of a scene that has none of its own
- **`vae`** (wire): the Wan 2.2 VAE
- **`first_frame`** (wire): the first scene starts with this picture
- **`every_scene`**: stands before the prompt of every scene
- **`people`**: who and what comes back, one line each: the name, a colon, how they look. Each scene gets only the lines of those that it names, so that nobody appears where they don't belong. Two names for one: *woman, nurse: about sixty*. For a picture from *References*: *ref_1 named [woman]: her face and hair*
- **`first_seed`** (advanced, default 42): the second scene gets the next one, and so on
- **`fps`** (advanced, default 12.5): frames per second
- **`memory_seconds`** (advanced, default 5): how many more seconds of the film so far the model hears, so that a voice changes less. 0: none
- **`memory_scale`** (advanced, default 0.05): how large it sees those seconds. 0.05: it only hears them. 0.5: half the width and height, for people or things that come back after a while
- **`seen_seconds`** (advanced, default 1): how many seconds of the scene before it sees and hears at full size, so that movement goes on at the same speed. 0: only the last picture
- **`memory_noise`** (advanced, default 0): a little noise on the smaller pictures of `memory_seconds`, and on a single given picture. 0: none
- **`memory_until`** (advanced, default 0.5): the part of the steps in which the model sees the scene before at the smaller size. 0.5: the first half, which decides movement and light. In all steps (1) it copies texture from the small pictures, and patterns appear
- **`together`** (default 0, one scene): how many seconds of the film one Run makes. 10: as many scenes as fit into 10 s, if your PC has room for that; the others come with the next Run. There is no join between them, and the weights are read only once for all, which helps with a slow SSD. Another number is used as you type it. *scene again* makes all of them again. Finished scenes stay as they are
- **`match_detail`** (advanced, default 1): keeps fine detail as strong as in the scene before, so that no pattern appears where they meet. 0: off
- **`guide_audio`** (wire): experimental. The sound of the whole clip, such as a speech or a song. Every scene gets its part of it, unchanged. After its end, the model makes the sound. *Talk* cuts a speech at its pauses
- **`stills_first`** (default off, experimental): the first Run makes stills of every scene, all together, and shows them side by side. Below each scene: click the one that begins it, *Make more stills* or *Use my picture…*. Then every clip begins with its still, as a new shot. `still: 7` above a scene chooses a still, `still: beach.png` a picture from the `input` folder, `still: no` none
- **`stills_each`** (advanced, default 2): how many stills of each scene, to choose from
- **`still_words`** (advanced): stands before the text of each still

Connect all four outputs: `prompt` to *Text Encode*, `latent` and `seed` to the sampler, `scene` to *Save Scene*.
