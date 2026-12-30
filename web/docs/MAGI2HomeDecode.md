Turns the result into pictures and sound. Connect `images`, `audio` and `fps` to *Create Video*. Several clips become several videos.

- **`samples`** (wire): `latent` from any sampler, also from MAGI-2-ComfyUI
- **`vae`** (wire): the Wan 2.2 VAE
- **`video`** (advanced, default all): the number of one video to decode, if the sampler made several
- **`drop_last_frames`** (advanced, default on): every clip gets two more frames, which nearly stand still; they are removed here with their sound. With `last_frame` it is four, and without a `first_frame` also the beginning that it needs. *VAE Decode* keeps them
- **`treble_db`** (default 0): more treble for a dull sound, 0 to 6 dB. Try 3
- **`even_loudness`** (default off): lifts quiet words and lowers loud passages, in each clip
- **`decoding`** (default auto, advanced): *auto* decodes faster on RTX 50, with nearly the same picture. *fast*: also on RTX 30 and 40. *same as before*: ComfyUI's own way
- **Since 2.8.4**, peaks that would crackle are lowered softly. An older workflow can sound a little different there

`treble_db` and `even_loudness` also change your own sound from `guide_audio`. In a continued clip, they change only the new part.

If decoding fails, the clip is saved in `output/latents`; *Load Latent* reads it.
