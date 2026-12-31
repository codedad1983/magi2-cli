Gives a clip the colors and the grain of another one, so that both fit into one film. Experimental.

The whole clip gets one and the same change, so nothing flickers. It needs no graphics card.

- **`clip`** (wire): the clip to change
- **`like`** (wire): the clip, or a picture, whose look it gets
- **`colors`** (default 1): how far its colors and its light move towards the other clip. 0: not at all
- **`grain`** (default 1): 1 gives it as much grain as the other clip. Grain that is there is never taken away
- **`contrast`** (advanced, default 1): lower it if the two clips show very different places. 0: only the average color and light move
- **`grain_seed`** (advanced): another number gives other grain
- **`fps`** (advanced): only for a clip that comes as pictures

Connect `video` to *Join Clips* or *Save Video*. It keeps the clip's sound.
