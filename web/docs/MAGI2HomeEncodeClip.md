Turns a finished video, from any model or camera, into samples for *Refiner*. *Decode* gives its sound back unchanged.

- **`video`** (wire): from *Load Video* or *Create Video*
- **`vae`** (wire): `wan2.2_vae.safetensors`
- **`fps`** (advanced, default 12.5): the clip is brought to this rate, and *Refiner* doubles it. 0: as the clip
- **`width`**, **`height`** (advanced, default 0): 0: as the clip, at most 1280×720 in area
