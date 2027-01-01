# Two clips with the same look

*MAGI-2 Home Match Look* gives a clip the colors, the light and the grain of another one. Use it before you join clips that don't fit together. It needs no graphics card. Experimental.

![A woman with a dog on a harbour wall in violet light, a station hall in warm light, and the woman again, now in the light of the station](../../samples/match_look.webp)

Left: the clip. Middle: the one it should look like. Right: the result.

1. Connect the clip to change to `clip`, and the one it should look like to `like`. A picture works too.
2. Connect `video` to the clip's slot of [Join Clips](join.md), or to *Save Video*.
3. Press Run.

| It looks … | Change |
|---|---|
| too strong | `colors` to 0.5 |
| wrong, because the clips show very different places | `contrast` (advanced) to 0 |
| too rough | `grain` to 0 |

The whole clip gets one change. If its light changes in the middle, that stays. Only the colors of the whole picture move, not those of single things.
