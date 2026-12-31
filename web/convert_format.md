# The tables that turn another pack's workflow into ours

`web/convert_core.js` calculates, `web/convert.js` is the button, one `web/convert_PACK.json` per pack says what becomes what. A new pack needs its table and its name in `TABLES` of convert.js.

```json
{
 "pack": "MAGI-2-ComfyUI", "by": "Alissonerdx",
 "types": {"MAGI2_MODEL": "MAGI2_HOME_MODEL"},
 "shared": {"vae": {"type": "VAELoader", "inputs": {"vae_name": {"is": "wan2.2_vae.safetensors"}}, "output": "VAE"}},
 "nodes": {
  "THEIR_CLASS": {
   "title": "what they call it",
   "widgets": ["seed", "control_after_generate", "steps"],
   "to": [{"name": "attention", "type": "MAGI2HomeAttention", "if": {"attention": ["Spark"]}, "inputs": {"model": "model"}},
          {"name": "sampler", "type": "MAGI2HomeKSampler", "inputs": {"model": ["@attention.model", "model"], "seed": "seed"}}],
   "outputs": {"samples": "@sampler.latent", "report": null},
   "lost": [{"input": "top_k", "unless": [8], "say": "top_k: ours always asks 8 experts."}],
   "say": ["one line that is always shown"]
  }
 }
}
```

- `notes`: `[{"has": "Setup.bat", "text": "…"}]`: a note in their examples that speaks of their buttons gets our text.
- `types`: the names of their wires -> ours.
- `prefixes`: `{"MAGI2": "name of the pack"}`, for packs whose class names differ only at the start: the keys of `nodes` then stand without it. If two tables know a workflow, the one that knows more of its inputs is taken.
- `widgets`: the names of their values in the order in which ComfyUI saves them (order of INPUT_TYPES without the sockets; after a seed comes `control_after_generate`).
- `before`: the orders of older versions, `[["seed", "steps"]]`, and `tell`: `{"grow": ["Off", "2 sizes"]}`, the values that tell them apart. The first order that fits is taken, the newest one first.
- `to`: our nodes, the main one last: it takes the place, the number and the mode of theirs. `[]`: their node goes away. No `to`: no counterpart, their node stays, muted, and the list names it.
- CONDITIONS, for `if` and `bypass`: all of them must hold, in a list `[{…}, {…}]` one is enough. `{"attention": ["Spark"]}`: it has one of these values. `true`: something is connected or written there, `false`: nothing. `{"not": [7]}`: it has a value, but none of these. `{"like": "non_moe"}`: its text fits this pattern. `"@name": false`: the node `name`, earlier in the same `to`, is not made. A value that an older workflow doesn't have counts as nothing.
- `if`: this node of ours is made only then. One that this installation doesn't have is not made either, unless it is the last. `bypass`: it is made, but bypassed.
- `inputs`: OUR input -> SOURCE. What isn't named, or gives nothing, keeps our default. A SOURCE is
  - `"steps"`: their input of this name, its wire or its value
  - `"swap.ram_cache_gb"`: the input `ram_cache_gb` of the node that is connected to their input `swap`. Nothing if that node is muted
  - `"model*.progressive_bpw"`: the same, from the first node up the wire `model` that has it, so past LoRAs
  - `"@attention.model"`: an output of another node of ours in the same `to`
  - `"+vae"`: a node from `shared`, made once per workflow
  - `[A, B]`: the first one that gives something. Not connected and an empty text give nothing
  - `{"is": 5}`: always this value
  - `{"if": CONDITIONS, "then": SOURCE, "else": SOURCE}`
  - `{"from": SOURCE, "values": {"theirs": "ours"}, "else": "ours"}`: other names for values. Without `else` unknown ones stay as they are; `null` is our default
  - `{"from": SOURCE, "times": 0.01, "plus": -8, "least": 1, "round": true}`: a number, calculated in this order; `"round": "down"`
  - `{"from": SOURCE, "or": "auto"}`: a file that isn't installed here becomes `auto`; without `or` it stays, and the list says so
  - `{"join": [A, B], "with": "\n\n"}`: several texts as one
  - an input that grows, `"refs.ref_*": {"list": [A, "images.image_*"]}`: ref_1, ref_2 …, a star takes all of theirs by number, those from muted nodes last. `"prompts.prompt_*": {"from": "prompts", "split": "---"}`: `---`, `blank_line`, `newline` or any other text, `{"by": "separator"}` if one of their inputs says it
  - `{"count": "prompts.prompt_*", "least": 2}`: how many there are
- `outputs`: THEIR output, all of them in their order -> SOURCE, or null: no counterpart.
- `passes`: their input that goes through when a node that goes away is bypassed.
- `lost`: a line for a setting that we don't have, shown if their value isn't one of `unless`; without `unless` if anything is connected or written there; with `if` only under these CONDITIONS. `{0}` is the value.
- `say`: lines that are always shown.
