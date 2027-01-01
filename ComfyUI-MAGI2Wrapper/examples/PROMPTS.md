# Writing an action prompt for MAGI-2

Open a [gallery clip](https://mesmer.tools/blog/magi-2), expand **Prompt & settings** and copy the prompt into **MAGI-2 Text Encode**. The workflow and API downloads include the same prompt. For image to video, describe what changes after your starting frame.

A short paragraph works for a single moving shot. Give the subject a starting position, describe the motion, say how the camera follows it and name a sound tied to a visible event. For example, try this five-second shot.

> A courier in a yellow raincoat skids to a stop on a flooded pier. Track beside the front bicycle wheel at water level. As the tire locks, a fan of spray wipes across the lens. Rise through the clearing spray to reveal a ferry leaving the pier just out of reach. A short rubber squeal gives way to the slap of water and a distant ferry horn.

For several cuts, the longer examples use MAGI-2’s [structured caption format](https://github.com/SandAI-org/MAGI-2/blob/main/inference/prompt_enhancement/prompts/t2v.md). The text encoder passes these instructions to the model. The timestamps guide generation and can drift.

- **Global description.** Give each character a distinct silhouette and one consistent prop or color. Name fixed landmarks and keep left and right clear.
- **Timeline segments.** End each segment on an action that can carry through the cut. For a fight, describe how the next person reacts and what the collision does to the setting.
- **Sound.** Match one distinct sound to each main contact. The model may still add unwanted voices or produce very quiet audio. The sampler generates the audio together with the video.

## Two worked examples

[Crashcut](media/crashcut-workflow.json) and [Crossfire](media/crossfire-workflow.json) condense a [community Seedance 2.5 rooftop prompt](https://www.reddit.com/r/Seedance_AI/comments/1x97lk3/seedance_25_anime_fight_prompt_a_fourshot_rooftop/). The 5.2-second version concentrates on the opening kick and fence rebound. The 10-second version has room for a third exchange at a steel vent before the final collision. Look at the vent around 5.6 seconds to see where the characters’ limbs become harder to follow.

[Rift](media/riftshort-workflow.json) borrows a technique from [Higgsfield’s Kling 4.5 duel breakdown](https://higgsfield.ai/@higgsfield.studio/blogs/kling-4-5-for-anime-3-scenes-breakdown-with-full-prompts). Give each material a separate rule. The rings stay flat, the fist carries its weight through the ring and the water forms heavy sheets. These examples were generated in ComfyUI with MAGI-2 INT8 ConvRot.
