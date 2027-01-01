# A prompt from one sentence

MAGI-2 wants long, exact prompts. *Idea* writes one from your sentence, on your PC. Nothing has to be downloaded: Qwen3.5-27B, which reads the prompts of MAGI-2, writes it too. **Experimental.**

**In *Templates*:** *MAGI-2 The prompt from one sentence*, or the file `magi2_home_idea.json`

## Steps

1. Write your idea into *Idea*, in any language.
2. Set `seconds` in *Idea* and in *Empty Latent* to the same length.
3. Press *Write the prompt*. It appears in the node. Change it if you like.
4. Press Run.

Without step 3, Run writes the prompt and makes the clip.

In your own workflow, connect *Idea* to `prompt` of *Text Encode*.

## A film from one sentence

*Idea* writes all scenes, [*Scenes*](scenes.md) makes them one after the other.

**In *Templates*:** *MAGI-2 A film from one sentence*, or the file `magi2_home_film.json`

1. Write your story into *Idea*. `scenes` is how many scenes, `seconds` how long each one is.
2. Press *Write the prompt*. Every scene gets its own box. Change what you like.
3. Press Run, once for each scene.

## Settings that matter

| Setting | What to do |
|---|---|
| `prompt` | Your changes stay when you change a setting. A new idea or the button writes a new prompt |
| `seed` | Another number gives another prompt |
| `picture` | The writer looks at it. `picture_is` says what it is: the first picture, a reference, or only for the idea |
| `writer`, advanced | *Ollama or LM Studio*, if you use one of them |

**Less than 24 GB on the card:** press *Download* in *Idea*. It fetches a smaller writer, Qwen3.5-9B, 7.3 GB.

[All settings](../reference/settings.md#magi-2-home-idea)

## Time

About 20 seconds on an RTX 5090 with Qwen3.5-27B. The next Run with the same idea takes none.
