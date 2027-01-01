Shows several pictures with their numbers and passes on the one you click. Example: *MAGI-2 Pictures first, then a clip*.

1. Press Run. The pictures appear here, and the nodes behind this one wait.
2. Click the best one and press Run again. The pictures are not made again, as long as you change nothing before this node.

- **`images`** (wire): from *Decode*, or any other pictures
- **`number`** (default 0): the picture that goes on. A click sets it, a second click takes it back. 0: the nodes behind this one wait

`image` goes to `first_frame` of *Empty Latent*, or to `ref_1` of *References*.
