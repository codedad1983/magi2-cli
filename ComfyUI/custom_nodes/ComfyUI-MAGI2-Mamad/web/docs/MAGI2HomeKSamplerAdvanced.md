*MAGI-2 Home Sampler* with every setting: those of ComfyUI's *KSampler (Advanced)* and MAGI-2's own. The page of *MAGI-2 Home Sampler* explains the rest.

- **`add_noise`** (advanced, default enable): disable: `latent_image` already holds noise, from a sampler that stopped earlier
- **`noise_seed`** (default 42): like `seed`
- **`cfg`** (default 1): MAGI-2 was made for 1, without a negative prompt. Any other value: twice the time
- **`start_at_step`, `end_at_step`** (advanced, default 0, 10000): how many steps to skip at the beginning, and the step after which it stops
- **`return_with_leftover_noise`** (advanced, default disable): enable: leaves the noise in, for the next sampler
- **`bits`** (default auto): auto: as `quality` says. A number from 1 to 4: all steps after the first. A plan for each step, such as `1*1+2.25*15`. `rise`: more bits where the SSD is fast enough; the same seed then gives another clip on another PC. 3.05 instead of 1.58 makes a step 8% longer (RTX PRO 4500, SSD 11.6 GB/s)
- **`video_shift`, `audio_shift`** (advanced, default 7, 3): higher: more steps at high noise, for picture and sound
- **`negative`** (wire): what you don't want in the clip, used only if `cfg` is not 1
- **`noise`** (wire): your own noise, instead of `noise_seed`
- **`sampler`** (wire): your own sampler, instead of `sampler_name`
- **`sigmas`** (wire): your own noise levels, from 1 to 0, instead of `steps` and `scheduler`

The sound has its own noise level and is as far as the picture in every step.
