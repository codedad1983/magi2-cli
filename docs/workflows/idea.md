# A prompt from one sentence

MAGI-2 wants long, exact prompts. *MAGI-2 Home Idea* writes one from your sentence, on your PC. Nothing has to be downloaded: Qwen3.5-27B, which reads the prompts of MAGI-2, writes it too. Experimental.

**Time:** about 1 minute on an RTX 5090 with Qwen3.5-27B. The next Run with the same idea takes none.

**File:** `magi2_home_idea.json`

1. Write your idea into *Idea*, in any language.
2. Press *Write the prompt*. It appears in the node.
3. Change it if you like, and press Run.

**Another prompt:** change `seed` in *Idea*.

**Less than 24 GB on the card:** put [qwen3.5_9b_w4a8_gptq.safetensors](https://huggingface.co/Comfy-Org/Qwen3.5/resolve/main/text_encoders/qwen3.5_9b_w4a8_gptq.safetensors), 7.3 GB, into `models/text_encoders`. *Idea* takes it by itself.

**Ollama or LM Studio:** choose it as `writer`, under the advanced settings.
