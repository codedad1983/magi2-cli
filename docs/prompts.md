# Write a prompt

MAGI-2 films what the prompt says, and learned from long, detailed descriptions. Write full sentences, in this order:

1. **Style and scene:** realistic or drawn, the place, the light, who is there. Give each person an age, hair and clothes.
2. **What happens:** one thing after the other. One or two actions fit into 5 seconds.
3. **Speech:** who speaks, how, and the words in quotation marks. About 12 words fit into 5 seconds.
4. **Camera:** "The camera stays still", "The camera follows her".
5. **Sounds:** "Audio: rain on umbrellas, many footsteps."
6. **Music:** "No music", or what it sounds like.

The node *MAGI-2 Home Prompt* has a field for each of these, and menus for shot, camera, light, look and sound. *Examples* in it fills in one of twelve scenes for you to change. Connect it to `prompt` of *Text Encode*.

## From one sentence

*MAGI-2 Home Idea* writes the long prompt from your sentence, on your PC: [A prompt from one sentence](workflows/idea.md).

## Speech

Name the speaker by something one sees, then the voice, then the words:

> The older woman with silver glasses says in a calm, low voice: "You changed the second page."

Against room noise around a voice, add: “Close microphone. One clear natural speaking voice in a quiet, dry room.” Put other sounds after the last word.

With two speakers, give each a sentence of their own. In the node, write one line for each: `The older woman (in a calm, low voice): You changed the second page.`

## No music

Write "No music." and name the sounds one should hear instead. The node does the first by itself: `music` is set to `none`. If writing appears in the picture, add "No captions."

## References

Use the name on the input: `ref_1`, `ref_2`. `@Image1`, `@Video1` and `@Audio1` work too, and so do `<image_1>`, `[Image 1]` and `@图片1` from other tools. Type `@` in a prompt to choose from the connected references. Begin with one line for each: what it shows, what to keep, what to leave out. Then use the name in the scene. [Example](#a-person-and-a-place-from-pictures)

## Several shots in one clip

Say how many shots there are, then describe each in a paragraph of its own: `Shot 1.`, `Shot 2.` Put the speech into the shot in which it is said. Look and sound of the whole clip come last. For a prompt of its own for each scene, use [*Scenes*](workflows/scenes.md). [Example](#four-shots-in-30-seconds)

**One view per shot:** give every camera view a shot of its own, also a close-up after a wide view. Several views in one shot can end up lying over each other.

**Several people:** in every shot, say how many there are and where each one stands: "Exactly four people, from left to right: Bruno in red, Olga in purple, Kofi in yellow, Mei in green." Otherwise the same person can appear twice.

**Second by second (experimental):** open *Timeline* in *Prompt*. Drag the blocks in its three rows, action, speech and camera, to the second where they belong. *+ Cut* begins another shot, *Show prompt* shows the result.

## Let an assistant write it

Copy [prompt-assistant.txt](prompt-assistant.txt) into any AI assistant and add your idea. Paste the answer into `from_assistant` of *MAGI-2 Home Prompt*.

The JSON of [Sand.ai's prompt helper](https://github.com/SandAI-org/MAGI-2/tree/main/inference/prompt_enhancement/prompts) works there too, and in *Text Encode*. The node turns it into the text that MAGI-2 was trained with.

## Five prompts to copy

### One person whispers

> A continuous realistic chest-up shot in a snowy pine forest on a bright winter morning. A woman of about thirty with freckles, a green wool hat and a dark blue parka crouches in front of the camera. Right behind her a huge brown moose walks slowly from left to right between the trees, its breath steaming. She does not turn around. She looks into the lens and whispers clearly in English, “They are very hard to spot.” Her face and mouth stay fully visible. The camera stays still. Close, clear whisper, hooves crunching in the snow, one deep snort. No music, no captions.

[Clip](../samples/moose.mp4)

### Two people talk

> Realistic drama, two-shot at eye level, daylight from a large window, shallow depth of field. In a small meeting room a young man in a grey sweater pushes a printed contract across the table. An older woman with silver glasses reads it, looks up and says: "You changed the second page." He swallows and answers: "I was hoping you would not notice." Neither of them moves. Audio: quiet air conditioning, paper sliding on wood, their two distinct voices, a distant phone.

[Clip](../samples/office.mp4)

### Many people, no speech

> Rush hour at a wide pedestrian crossing in the rain, filmed from eye level with a still camera. Dozens of people with umbrellas in many colours cross in both directions, pass in front of each other and hide each other for a moment. A boy in a yellow raincoat runs from left to right through the crowd. Realistic, natural light, sharp reflections on the wet street. Audio: rain on umbrellas, many footsteps, a ticking crossing signal, distant traffic.

[Clip](../samples/crossing.mp4)

### A person and a place from pictures

> ref_1: the woman. Keep her face, her hair and her clothes. Leave out her pose and the background.
> ref_2: the kitchen. Keep the room, the furniture and the light. Leave out any people.
>
> One continuous shot of five seconds without a cut. From the first moment on, the woman from ref_1 sits at the table in the kitchen from ref_2. She pours tea into a white cup, puts the pot down and lifts the cup to her mouth. The camera stands still. Sound: tea running into the cup, the pot touching the table.

[Workflow](workflows/references.md)

### Four shots in 30 seconds

<details><summary>Show the prompt</summary>

> A 30-second photorealistic horror film in first-person view, seen directly through the eyes of Daniel, a terrified man on the run. Clean full-frame widescreen picture, sharp from edge to edge. Four shots, joined by hard cuts.
>
> Shot 1, short. A long corridor in the Backrooms: damp beige carpet, low ceiling, humming fluorescent tubes, old yellow wallpaper with a pattern of faded brown flowers. Daniel's bare right hand reaches out and touches one of the printed flowers while he mutters in a hoarse voice: "Day three. Still no way out." The flower unfolds under his finger into a real orange and black butterfly and flutters away. He whispers: "What?"
>
> Shot 2, short. Looking down the same corridor. The humming stops. In one fast wave, from the far end towards us, all the flowers on both walls open into thousands of orange and black butterflies. The right wall bulges and rips open, and a huge four-legged monster bursts out. Its whole body is covered in a thick, living coat of orange and black butterflies, their wings beating all over its back, shoulders and legs. Between the wings, dark roses and thorny stems. Its head is one giant dark red rose. The petals peel back from a round throat full of thorn teeth, and it roars straight at us.
>
> Shot 3, the longest shot, one continuous and violently fast chase. Daniel runs for his life, looking back over his shoulder. The view bounces hard up and down with every step, the walls streak past in motion blur. Butterflies cover both walls and burst into the air in clouds as the monster charges through them. It gallops towards us on the carpet, faster than he can run, getting bigger and bigger. He screams: "Go, go, go!" Then it jumps up onto the left wall and gallops along the wall itself: its body is turned completely sideways, all four feet are on the wallpaper, its back points at the opposite wall, and the carpet below it is empty. Its claws rip long strips of wallpaper loose and the lights burst as it passes. It overtakes the light, leaps off the wall straight at our face, the thorn mouth wide open. Daniel spins around: right in front of him is a white door with warm light beneath it. His hand slams down the handle, he crashes through, and the door bangs shut behind him.
>
> Shot 4. Sudden calm. A cosy living room in golden evening light, a ticking clock, soup steaming on the table. A woman in a green sweater stands close to us, in front of old yellow wallpaper with a pattern of faded brown flowers. She turns to us with a relieved smile and says at once: "Daniel? You're home!" While she is still speaking, the flowers on the wall behind her begin to open, one after another, into orange and black butterflies. The clock stops. Her smile fades at the look on his face, and she asks: "What is it?" Now the whole wall behind her is alive with beating wings. It bulges, tears open, and the giant dark red rose slowly pushes out right behind her shoulder. She hears the rustling and turns her head. The petals peel open. Cut to black.
>
> Look: gritty realism, natural motion blur, tactile detail on dusty wings, wet petals and torn paper. Sickly greenish-yellow light in the corridor, warm golden light in the living room.
>
> Sound, loud and close: electric hum, pounding footsteps, ragged panting, screaming, thousands of wings swelling into a storm, ripping paper, bursting lights, a deep deafening roar. After the door bangs shut: only breathing and a ticking clock, then the dry rustle of wings growing behind her. No music.

</details>

[Workflow](workflows/30-seconds.md)
