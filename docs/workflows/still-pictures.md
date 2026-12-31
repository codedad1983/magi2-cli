# Still pictures

MAGI-2 makes a picture instead of a clip when `seconds` in *Empty Latent* is 0. Several in one Run share the reading from the SSD: on an RTX 5090, two at 896×512 took 14.6 s per step, one took 14.3 s.

![A woman in a green wool hat smiles at the camera, behind her stands a moose in a snowy forest](../../samples/still_picture.jpg)

*896×512, 16 steps, seed 42. RTX 5090: 4 min 6 s.*

## One picture

**In *Templates*:** *MAGI-2 One still picture*, or the file `magi2_home_still_picture.json`

## Several, and the best becomes a clip

**In *Templates*:** *MAGI-2 Pictures first, then a clip*, or the file `magi2_home_choose_picture.json`

1. In *Text Encode: pictures*, write what the picture shows; in *Text Encode: clip*, what happens then.
2. Press Run. The pictures appear in *Choose Picture*. The clip waits.
3. Click the best one and press Run again. It becomes the first picture of the clip.

The pictures are not made again as long as you change nothing before *Choose Picture* and ComfyUI stays open. If ComfyUI needed the RAM and dropped them, the same seed makes them again.

| To get | Change |
|---|---|
| Other pictures | `seed` in *Sampler: pictures* |
| More pictures | `batch_size` in *Empty Latent: pictures* |
| Pictures of several prompts | *Text Encode (Several Prompts)* instead of *Text Encode: pictures* |
| Another clip of the same picture | `seed` in *Sampler: clip* |
| All pictures as files | Connect *Save Image* to *Decode: pictures* |

## As a reference

A picture can also show the clip who somebody is, without being its first picture. Connect `image` of *Choose Picture* to `ref_1` of [*References*](references.md), in the place of *Load Image*.

*Choose Picture* takes pictures from any node, also from other models.

For a film with stills of every scene: [Storyboard](storyboard.md).
