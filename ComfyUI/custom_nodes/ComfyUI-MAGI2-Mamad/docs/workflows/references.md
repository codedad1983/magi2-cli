# Follow a person, object, place or voice

Give the model a picture of who or what appears in the clip, a video with a movement, or a sound with a voice. **Experimental:** make several seeds and keep the best.

[A movement or a picture](#steps) · [A voice](#a-voice) · [A person at 1280×720](#a-person-at-1280720-8-steps) · [Several pictures, several prompts](#several-pictures-several-prompts-8-steps) · [A rough 3D scene](rough-scene.md)

**In *Templates*:** *MAGI-2 Follow the movement in a video*, or the file `magi2_home_references.json`

Also as [one block](text-to-video.md#as-one-block) for your own workflows: *MAGI-2 References*.

## Steps

The workflow is set up for a video.

**A video**

1. In *ref_1*, choose a video of someone who moves, 2 to 30 seconds long.
2. In the prompt, call it `ref_1` and say what follows it. The example: a robot that dances exactly the movements of the dancer in `ref_1`.
3. Press Run.

**A picture**

1. Select *ref_2* and press Ctrl+B to switch it on. If you want no video, switch *ref_1* off in the same way.
2. Choose the picture and call it `ref_2` in the prompt, such as "The person from ref_2, with the same face, hair and clothes, sits at a table."
3. Press Run.

**More:** a new input appears when the last one is connected. Its name is the one for the prompt; `@Image1`, `@Video1` and `@Audio1` work too. MAGI-2 was made for up to 50 pictures, 10 videos and 10 sounds, and for 60 seconds of videos and of sounds in all.

## A voice

A person speaks your words with the voice from your sound.

**In *Templates*:** *MAGI-2 Speak with the voice from your sound*, or the file `magi2_home_voice.json`

1. In *The voice*, choose 2 to 30 seconds of one person who speaks, without music.
2. In the prompt, write the new words in quotation marks. Press Run.

To show the person too, switch on *The person* with Ctrl+B and describe it in the prompt as `ref_2`.

## A person at 1280×720, 8 steps

**In *Templates*:** *MAGI-2 1280x720, person from your picture*, or the file `magi2_home_references_small_steps.json`

A person or an object from your picture in a new scene, with [Alissonerdx's LoRA](lora-8-steps.md) and the first six steps [at a smaller size](small-steps.md).

1. Press *Download* in *Load Model*, if files are missing.
2. Choose the picture in *Person or object*. For a second one, select *Place* and press Ctrl+B.
3. In the prompt, write one line per picture: what to keep, what to leave out. Then use its name in the scene, as in the example.
4. Press Run.

## Several pictures, several prompts, 8 steps

Up to 8 pictures for several clips in one run, with [Alissonerdx's LoRA](lora-8-steps.md).

**In *Templates*:** *MAGI-2 Several pictures in several clips*, or the file `magi2_home_references_lora_prompts.json`

1. Press *Download* in *Load Model*, if files are missing.
2. Choose your pictures in *Picture 1* and *Picture 2*. For more, select *Picture 3* to *Picture 8* and press Ctrl+B.
3. In every prompt, write one line per picture: what it shows, what to keep, what to leave out. Then use its name in the scene. The workflow holds two examples.
4. For more clips, raise `prompts`.
5. Press Run. Every prompt becomes its own video.

## Settings that matter

| Setting | Node | What to do |
|---|---|---|
| `take` | *References* | *choose*: a menu for each reference, such as *person*, *movement* or *camera and cuts*. It writes the line for the prompt |
| `video_scale` | *Encode References* | 0.5, as in the workflow: a quarter of the computing of full size |
| `image_scale` | *Encode References* | 1 for one picture. With several, 0.5 |
| `detail` | *References*, *Encode References* | *leave out what looks alike*: smooth areas, black borders and what a video repeats are not computed. Shorter steps |
| `video_sound` | *References* | Off in the workflow. On: the sound inside the video is used too |

## Time

Every reference makes each step longer. For a clip of 5 seconds at 896×512, a picture at full size adds a seventh to what the card computes. A video of 5 seconds adds a quarter with `video_scale` 0.5 and doubles it with 1.

## Problems

- **The clip cuts, or begins with your picture.** This is common with pictures: four of our five clips did it. Try another seed. [Results](../results.md#what-was-judged)
- **The movement gets lost** after a sudden change of direction in the reference video. Choose a steadier movement.
- **"The text was encoded with references, but this sampler gets none."** Connect *Encode References* to `ref_latents` of the sampler.
