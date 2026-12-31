# A story of 60 seconds

**Experimental.** One clip of 30 to 120 seconds with sound, made in one go, without a join.

**In *Templates*:** *MAGI-2 A story of 60 seconds*, or the file `magi2_home_60_seconds.json`

## Steps

1. Look at *Time Estimate* first: a long clip needs much more of the card than a short one.
2. Try the first shot alone: press *Only shot 1* in *Empty Latent*, then Run.
3. Take the whole story again and press Run.

## The prompt

MAGI-2 follows a timeline. Keep this order:

1. **Style** of the whole film, in one sentence, with "No music" if you want none.
2. **Who:** a name, age, hair, clothes and voice for each person. Say that they stay the same in every shot.
3. **Where:** one place, with the things that matter later.
4. **Shots** with their times: `SHOT 2 (10.0s-20.0s)`. The last time is the one in `seconds`.
5. In each shot: what happens at which second, who says what, what one hears.

Two or three actions and one short line of speech fit into 10 seconds. Name a person in every shot by the same name.

## How long it takes

Calculated, from Run to the MP4, for the settings of this workflow, 64 GB of RAM and an SSD at 7 GB/s:

| Seconds | 720×512, RTX 5090 | 720×512, RTX 4090 | 1280×720, RTX 5090 |
|---|---|---|---|
| 45 | 5 min | 8 min | 19 min |
| 60 | 7 min | 14 min | too long for the card |
| 90 | 12 min | 29 min | too long for the card |
| 120 | 18 min | too long for the card | too long for the card |

By the same calculation, the longest clip is 53 seconds at 1280×720 with 32 GB of card memory, and 44 seconds at 720×512 with 16 GB.

## Settings that matter

| Setting | Node | What to do |
|---|---|---|
| `seconds` | *Empty Latent* | The length. Change the times in the prompt too |
| `nearby_seconds` | *Attention* | -1: automatic, 4 seconds. Lower: faster. If people or light change in the later part, take 8, or 0 for off |
| `method`, `first_step` | *Attention* | `mamad`, 2, for the steps in which every moment still sees the whole clip |

`nearby_seconds` works in the second half of the steps. In the first half, where people, places and movement are decided, every moment sees the whole clip. After that, it sees the seconds around it, and all of the sound, the prompt and the references. Nothing is cut into parts, so there is no join. Clips up to 30 seconds stay as they are.

## Other ways to a long film

- [*Scenes*](scenes.md): one scene after the other. You look at each and make a bad one again.
- [*Continue Clip*](continue.md): a finished clip goes on.

## Problems

- **"Probably does not fit", or the card runs out of memory.** Lower `seconds` or the size.
- **A shot is missing or comes too late.** Fewer actions in each shot.
- **A person changes.** Describe them again, in the same words, in that shot. Or connect a picture: [References](references.md).
