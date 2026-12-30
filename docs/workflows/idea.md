# A prompt from one sentence

MAGI-2 wants long, exact prompts. *MAGI-2 Home Idea* writes one from your sentence, on your PC. Nothing has to be downloaded: Qwen3.5-27B, which reads the prompts of MAGI-2, writes it too. Experimental.

**Time:** about 20 seconds on an RTX 5090 with Qwen3.5-27B. The next Run with the same idea takes none.

**In *Templates*:** *MAGI-2 The prompt from one sentence*, or the file `magi2_home_idea.json`

1. Write your idea into *Idea*, in any language.
2. Press *Write the prompt*. It appears in the node.
3. Change it if you like, and press Run. Your text stays when you change a setting. A new idea or the button writes a new one.

## A film from one sentence

**In *Templates*:** *MAGI-2 A film from one sentence*, or the file `magi2_home_film.json`

*Idea* writes all scenes, *Scenes* makes them one after the other. In *Idea*, `scenes` is how many and `seconds` how long each one is. Press *Write the prompt*: every scene gets its own box. Change what you like, then press Run once for each scene. [Several scenes](scenes.md)

## Settings that matter

**Another prompt:** change `seed` in *Idea*.

**Less than 24 GB on the card:** *Idea* offers a smaller writer, Qwen3.5-9B, 7.3 GB: press *Download* in the node.

**Ollama or LM Studio:** choose it as `writer`, under the advanced settings.
