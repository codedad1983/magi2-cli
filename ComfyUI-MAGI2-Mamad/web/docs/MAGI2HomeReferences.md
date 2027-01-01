Experimental. What the clip should follow: people, objects, places, styles, movements, voices.

Connect one picture, video or sound per slot. A new slot appears when the last one is connected. In the prompt, use the names of the inputs, such as `ref_1`, and say what to keep. Connect the output to *Text Encode* and to *Encode References*.

- **`ref_1`, `ref_2` …** (wires): up to 100, from *Load Image*, *Load Video* or *Load Audio*. Videos and sounds best run 2 to 30 s
- **`video_sound`** (advanced, default on): also uses the sound inside the videos
- **`too_long`** (advanced, default whole): for a video or sound of more than 30 s. whole: all of it is used. cut: only its first 30 s
- **`several_pictures`** (advanced, default one video): when one input brings several pictures. one video: they are its frames. one reference each: the names after them move on, and the report shows the new ones
- **`fps`** (advanced, default 12.5): frames per second of a video that comes as pictures
- **`detail`** (default all): *leave out what looks alike* leaves out smooth areas, black borders and what a video repeats, for the references of this node. Shorter steps
- **`leave_out`** (advanced, default 0.5): the most that `detail` leaves out, as a share of each picture and video. The larger number counts, here or in *Encode References*
- **`take`** (default as written): *choose* shows a menu for each of the first nine references: camera, cuts and movement (a rough 3D scene), camera and cuts, movement, person, clothes, thing, place, look, voice. Each choice puts a line in front of every prompt, and the node shows it. *as written*: only what your prompt says
- **`references`** (wire): more references, from *MAGI-2 Home Reference* or another pack. They count on after the ones here
- **`files`** (advanced): more pictures, videos and sounds by their path, one per line. They count on after the connected inputs. A name alone is looked for in ComfyUI's folder `input`. *Save Clip*, *Save Latent* and *Scenes* leave full paths out of the workflow in the clip; other save nodes write them into it

To give a video another sound, use *MAGI-2 Home Reference*.
