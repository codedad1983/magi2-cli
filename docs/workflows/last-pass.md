# Skin and detail from MiniMax H3

Experimental. Your finished MAGI-2 clip goes through another video model once more, with little noise, meant for finer skin, hair and cloth. It comes out at 1344×768 and 25 fps, with the sound of your clip. Needs 42 GB of further files.

On an RTX 4090, 5 seconds took 2 min 7 s from Run to the finished MP4, and used nearly all of its 24 GB and about 34 GB of RAM.

**In *Templates*:** *MAGI-2 Skin and detail from MiniMax H3*, or the file `magi2_home_last_pass_h3.json`. All nodes but *Compare Clips* are ComfyUI's own.

## Steps

1. Update ComfyUI to 0.50 or newer.
2. Open the workflow. ComfyUI offers the missing files (42 GB).
3. Choose the clip in *Your clip*.
4. In the prompt, describe the clip as it should be.
5. Press Run. Below the new clip, you see old and new side by side.

Without saving first: connect `images` and `audio` of *Decode* in place of *Get Video Components*.

## Keep a face

Low noise keeps faces similar, not the same. Give H3 the picture that you gave MAGI-2:

1. Choose it in *Same person*.
2. Select that node and press Ctrl+B.
3. Write `<Picture 1>` in the prompt where the person appears: *The woman in <Picture 1> …*

Up to nine pictures: `<Picture 2>` is the next one that you connect.

## Settings

| Setting | What to do |
|---|---|
| `denoise` | 0.2 in the example. 0.3 brings more detail, but it can change expressions: eyes close, a mouth looks different |
| `steps` | 4, with the LoRA. Without it (Ctrl+B): 8 |
| *Upscale Image* and *Reference to Video* | the same `width` and `height` in both, multiples of 32. Tall clips: 768×1344 |
| *Run Frame Interpolation Model* | makes 25 fps out of 12.5. For a clip that has 25, turn it off (Ctrl+B) |

## Problems

- **The end is missing.** H3 knows only certain lengths, so up to half a second can be cut. Make the clip a little longer.
- **An error about missing audio.** For a silent clip, connect *Empty Audio* to *VAE Encode Audio*, and nothing to `audio` of *Create Video*.

## Or without H3

[*Improve Clip*](improve.md) sends the clip through MAGI-2 itself once more and needs no further files. The [refiner](refiner.md) makes the clip twice as large.

## Files

From [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3). [MiniMax's own licence](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE) applies to its model.

| File | Folder in `models` | Size |
|---|---|---|
| `minimax_h3_ref2va_pruned_int8_convrot.safetensors` | `diffusion_models` | 21.0 GB |
| `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` | `text_encoders` | 15.7 GB |
| `minimax_h3_video_vae_int8_convrot.safetensors` | `vae` | 2.8 GB |
| `minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors` | `loras` | 2.0 GB |
| `minimax_h3_audio_vae_fp32.safetensors` | `vae` | 0.6 GB |
| [`film_net_fp16.safetensors`](https://huggingface.co/Comfy-Org/frame_interpolation/resolve/main/frame_interpolation/film_net_fp16.safetensors) | `frame_interpolation` | under 0.1 GB |
