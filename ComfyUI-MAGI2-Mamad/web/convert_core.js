// Turns a workflow made for another pack into one for ours. Only the calculation, without a page: convert.js is the button, convert_format.md explains the tables.
const nothing = got => got == null || !("wire" in got) && (got.value == null || typeof got.value === "string" && !got.value.trim());
const same = (some, value) => some.some(x => String(x) === String(value));
const WIDGETS = new Set(["INT", "FLOAT", "STRING", "BOOLEAN", "COMBO"]), GONE = [2, 4];                // muted, bypassed
const EXIT = -20;                                                    // ComfyUI's number for what leaves a subgraph
const base = name => String(name).split(/[\\/]/).at(-1).toLowerCase();
const seedy = i => i.options.control_after_generate || i.kind === "INT" && /^(noise_)?seed$/.test(i.name);

/** The inputs of a node from ComfyUI's object_info, in the order in which they are saved: [{name, kind, options, choices, widget, grows, inside}] */
export function inputs(def) {
  const read = part => Object.entries(part ?? {}).map(([name, [type, options = {}]]) => {
    const choices = Array.isArray(type) ? type : type === "COMBO" ? options.options ?? [] : null, kind = choices ? "COMBO" : type;
    if (kind === "COMFY_DYNAMICCOMBO_V3") return { name, kind, options, widget: true, choices: options.options.map(o => o.key), inside: Object.fromEntries(options.options.map(o => [o.key, [...read(o.inputs?.required), ...read(o.inputs?.optional)]])) };
    if (kind === "COMFY_AUTOGROW_V3") return { name, kind, options, grows: Object.values({ ...options.template?.input?.required, ...options.template?.input?.optional })[0]?.[0] ?? "*" };
    return { name, kind, options, choices, widget: WIDGETS.has(kind) && !options.forceInput };
  });
  return [...read(def?.input?.required), ...read(def?.input?.optional)];
}
/** The names of a node's values in the order in which ComfyUI saves them. */
const saved = def => inputs(def).filter(i => i.widget).flatMap(i => seedy(i) ? [i.name, "control_after_generate"] : [i.name]);
/** The names of their saved values. An older version of the pack may have saved them in another order: then the one whose telling values fit. */
function layout(entry, values) {
  const fits = names => Object.entries(entry.tell ?? {}).every(([name, some]) => { const at = names.indexOf(name); return at < 0 || at >= values.length || same(some, values[at]); });
  return entry.before ? [entry.widgets, ...entry.before].find(fits) ?? entry.widgets : entry.widgets;
}
const slotOf = (def, slot) => typeof slot === "number" ? slot : Math.max(0, (def?.output_name ?? []).indexOf(slot));
const first = ({ choices, options, kind }) => options.default ?? (choices ? choices[0] ?? "" : kind === "BOOLEAN" ? false : kind === "STRING" ? "" : options.min ?? 0);

export function known(table, type = "") {
  if (Object.hasOwn(table.nodes, type)) return table.nodes[type];
  for (const prefix of Object.keys(table.prefixes ?? {}).sort((a, b) => b.length - a.length))
    if (type.startsWith(prefix) && Object.hasOwn(table.nodes, type.slice(prefix.length))) return table.nodes[type.slice(prefix.length)];
}
const graphs = flow => [flow, ...flow.definitions?.subgraphs ?? []];
/** Every node of a saved workflow or of a prompt for the API: {type, names of its inputs} */
export function types(flow) {
  if (!Array.isArray(flow?.nodes)) return Object.values(flow ?? {}).filter(n => n?.class_type).map(n => ({ type: n.class_type, names: Object.keys(n.inputs ?? {}) }));
  return graphs(flow).flatMap(g => g.nodes.map(n => ({ type: n.type, names: (n.inputs ?? []).map(i => i.name) })));
}
/** The table that knows these nodes. Two packs may use the same names: then the one that knows more of their inputs. */
export function choose(types, tables) {
  let best = null, most = 0;
  for (const table of tables) {
    let points = 0;
    for (const { type, names } of types) {
      const entry = known(table, type);
      if (!entry) continue;
      const words = new Set([...entry.widgets ?? [], ...JSON.stringify([entry.to, entry.outputs, entry.lost]).match(/\w+/g) ?? []]);
      points += 1 + names.filter(n => words.has(n)).length / (names.length || 1);
    }
    if (points > most) [best, most] = [table, points];
  }
  return best;
}

/** One graph. nodes: id -> {id, type, mode, values, wires: name -> {id, slot}}. slot is a name at their nodes, a number elsewhere. */
class Graph {
  constructor(nodes, table, defs, report, next) {
    Object.assign(this, { nodes, table, defs, report, next, shared: {}, made: new Map(), deep: 0, trail: new Map() });
    for (const node of nodes.values()) node.entry = known(table, node.type);
  }

  say(node, text, value) {
    if (!this.report.lines.some(l => l.id === node.id && l.text === text && String(l.value) === String(value))) this.report.lines.push({ id: node.id, title: node.entry?.title ?? node.type, text, value });
  }

  /** The node behind their input, through Reroutes. */
  before(node, name) {
    let wire = node.wires[name];
    for (let i = 0; wire && i < 50; i++) {
      const at = this.nodes.get(wire.id);
      if (at?.type !== "Reroute") return at;
      wire = Object.values(at.wires)[0];
    }
  }

  /** What their input gives: {wire}, {value} or nothing. */
  input(node, name) {
    if (node.wires[name]) return this.wire(node.wires[name]);
    if (name in node.values) return { value: node.values[name], names: [[node.id, name]] };
    const dot = name.indexOf(".");
    if (name[dot - 1] === "*") {                                     // "model*.bits": the first node up that wire which has it
      for (let i = 0, at = this.before(node, name.slice(0, dot - 1)); at && i < 50; i++, at = this.before(at, name.slice(0, dot - 1))) {
        const got = !GONE.includes(at.mode) && this.input(at, name.slice(dot + 1));
        if (got) return got;
      }
      return;
    }
    const at = dot > 0 && this.before(node, name.slice(0, dot));
    return at && !GONE.includes(at.mode) ? this.input(at, name.slice(dot + 1)) : undefined;
  }

  /** Where a wire comes from in the new workflow. */
  wire(wire) {
    const node = this.nodes.get(wire.id);
    if (!node?.entry?.to) return { wire };                           // not theirs, or it stays
    if (this.deep > 100) return;
    if (!node.entry.to.length && GONE.includes(node.mode)) return node.mode === 4 && node.wires[node.entry.passes] ? this.wire(node.wires[node.entry.passes]) : undefined;
    const to = node.entry.outputs?.[wire.slot];
    if (to == null) return this.say(node, "Its output {0} has no counterpart: what was connected there is not connected any more.", wire.slot);
    this.deep++;
    const got = this.source(to, node);
    this.deep--;
    return got;
  }

  holds(conditions, node) {
    if (Array.isArray(conditions)) return conditions.some(c => this.holds(c, node));
    return Object.entries(conditions ?? {}).every(([name, want]) => {
      if (name[0] === "@") return want === name.slice(1) in node.ours;
      const got = this.input(node, name), none = nothing(got);
      if (typeof want === "boolean") return want !== none;
      if (none || "wire" in got) return false;
      return Array.isArray(want) ? same(want, got.value) : want.like ? new RegExp(want.like, "i").test(got.value) : !same(want.not, got.value);
    });
  }

  source(from, node) {
    if (Array.isArray(from)) {
      for (const one of from) {
        const got = this.source(one, node);
        if (!nothing(got)) return got;
      }
      return;
    }
    if (typeof from === "string") {
      if (from[0] === "@") {
        const [name, output] = from.slice(1).split("."), at = node.ours?.[name];
        return at && { wire: { id: at.id, slot: slotOf(this.defs[at.type], output) } };
      }
      return from[0] === "+" ? this.common(from.slice(1), node) : this.input(node, from);
    }
    if (from == null || typeof from !== "object") return;
    if ("is" in from) return { value: from.is };
    if (from.if && !("from" in from) && !from.join) return this.source(this.holds(from.if, node) ? from.then : from.else, node);
    if (from.if && !this.holds(from.if, node)) return;
    if (from.join) {
      const got = from.join.map(one => this.source(one, node)).filter(g => !nothing(g)), wire = got.find(g => "wire" in g);
      if (wire && got.length > 1) this.say(node, "Of its texts, only the connected one is used.");
      return wire ?? (got.length ? { value: got.map(g => String(g.value).trim()).join(from.with ?? "\n\n"), names: got.length === 1 ? got[0].names : [] } : undefined);
    }
    const got = this.source(from.from, node);
    if (nothing(got) || "wire" in got) return got;
    let { value } = got;
    if (from.values) {
      if (Object.hasOwn(from.values, String(value))) value = from.values[String(value)];
      else if ("else" in from) value = from.else;
      if (value === null) return;                                    // our default
    }
    if (["times", "plus", "least", "round"].some(k => k in from)) {
      value = Number(value) * (from.times ?? 1) + (from.plus ?? 0);
      if (from.round) value = from.round === "down" ? Math.floor(value) : Math.round(value);
      value = +Math.max(from.least ?? -Infinity, value).toFixed(6);
      if (!Number.isFinite(value)) return;
    }
    return { ...got, value, ..."or" in from ? { or: from.or } : {} };
  }

  /** A node of ours that the whole workflow needs once. */
  common(name, node) {
    let at = this.shared[name];
    if (!at) {
      const { type, inputs, output } = this.table.shared[name];
      at = this.shared[name] = { id: this.next(), type, mode: 0, spec: { inputs }, near: node, slot: output, extra: true };
      this.made.set(at.id, at);
      this.fill(at, node);
    }
    return { wire: { id: at.id, slot: slotOf(this.defs[at.type], at.slot) } };
  }

  /** What goes into an input that grows. */
  several(spec, node) {
    if (spec.split) {
      const got = this.source(spec.from, node);
      if (nothing(got)) return [];
      if ("wire" in got) return [got];
      const by = typeof spec.split === "string" ? spec.split : (v => spec.split[v] ?? v ?? "---")(this.input(node, spec.split.by)?.value);
      return String(got.value).split({ "---": /^[ \t]*---+[ \t]*$/m, blank_line: /\r?\n\s*\r?\n/, newline: /\r?\n/ }[by] ?? by).map(t => t.trim()).filter(Boolean).map(value => ({ value }));
    }
    const have = [...new Set([...Object.keys(node.wires), ...Object.keys(node.values)])];
    const all = spec.list.flatMap(one => {
      if (typeof one !== "string" || !one.includes("*")) return [one];
      const [start, end] = one.split("*"), number = n => Number(n.slice(start.length, n.length - end.length));
      return have.filter(n => n.startsWith(start) && n.endsWith(end) && Number.isInteger(number(n))).sort((a, b) => number(a) - number(b));
    });
    const off = one => typeof one === "string" && node.wires[one] && GONE.includes(this.nodes.get(node.wires[one].id)?.mode);
    return [...all.filter(one => !off(one)), ...all.filter(off)].map(one => this.source(one, node)).filter(g => !nothing(g));
  }

  /** The values and wires of one node of ours. */
  fill(at, node) {
    const { spec } = at, given = {}, def = this.defs[at.type];
    Object.assign(at, { values: {}, wires: {}, grown: {} });
    for (const [name, from] of Object.entries(spec.inputs ?? {})) {
      if (name.includes("*")) this.several(from, node).forEach((got, i) => { given[name.replace("*", i + 1)] = got; at.grown[name.split(".")[0]] = i + 1; });
      else if (!from?.count) given[name] = this.source(from, node);
    }
    for (const [name, from] of Object.entries(spec.inputs ?? {})) if (from?.count) given[name] = { value: String(Math.max(from.least ?? 0, at.grown[from.count.split(".")[0]] ?? 0)) };
    for (const [name, got] of Object.entries(given)) if (got && "wire" in got) {
      at.wires[name] = got.wire;
      for (const [theirs, wire] of Object.entries(node.wires)) if (wire === got.wire) this.trail.set(`${node.id} ${theirs}`, [at.id, name]);
    }
    const put = input => {
      const got = given[input.name], has = got && "value" in got;
      at.values[input.name] = has ? this.fits(input, got, node) : first(input);
      if (has) for (const [id, name] of got.names ?? []) this.trail.set(`${id} ${name}`, [at.id, input.name]);
      if (seedy(input)) at.values.control_after_generate = given.control_after_generate?.value ?? "fixed";
      for (const inner of input.inside?.[at.values[input.name]] ?? []) if (inner.widget) put({ ...inner, name: `${input.name}.${inner.name}` });
    };
    for (const input of inputs(def)) if (input.widget) put(input);
  }

  /** A value as our input takes it. */
  fits(input, { value, or, ...got }, node) {
    if (input.choices) {
      if (same(input.choices, value)) return input.choices.find(x => String(x) === String(value));
      const near = input.choices.find(x => base(x) === base(value));
      if (near !== undefined) return near;
      const now = or ?? first(input);
      if (or === undefined && /\.\w+$/.test(value)) { this.say(node, "{0} is not installed here.", value); return value; }
      this.say(node, or === undefined && !/\.\w+$/.test(value) && input.choices.length ? "{0} has no counterpart. Now: {1}" : "{0} is not installed here. Now: {1}", [value, now]);
      return now;
    }
    if (input.kind === "INT" || input.kind === "FLOAT") {
      const number = Number(value), { min = -Infinity, max = Infinity } = input.options;
      if (!Number.isFinite(number)) return first(input);
      const now = Math.min(max, Math.max(min, input.kind === "INT" ? Math.round(number) : number));
      if (Math.abs(now - number) > .5) this.say(node, "{0} is outside what our input takes. Now: {1}", [value, now]);
      return now;
    }
    return input.kind === "BOOLEAN" ? value === true || value === "true" : String(value);
  }

  run() {
    const theirs = [...this.nodes.values()].filter(n => n.entry?.to), stay = [...this.nodes.values()].filter(n => n.entry && !n.entry.to);
    for (const node of theirs) {                                     // all numbers first: a node may stand before the one it is wired to
      node.ours = {};
      const made = node.entry.to.filter((spec, i, all) => (this.defs[spec.type] || i === all.length - 1) && (!spec.if || this.holds(spec.if, node)) && (node.ours[spec.name] = {}));
      made.forEach((spec, i) => {
        const extra = i < made.length - 1, at = { id: extra ? this.next() : node.id, type: spec.type, spec, near: node, extra };
        node.ours[spec.name] = at;
        this.made.set(at.id, at);
      });
    }
    for (const node of theirs) {
      for (const at of Object.values(node.ours)) {
        this.fill(at, node);
        at.mode = !node.mode && at.spec.bypass && this.holds(at.spec.bypass, node) ? 4 : node.mode;
      }
      this.report.changed.push({ id: node.id, title: node.entry.title ?? node.type, to: Object.values(node.ours).map(at => at.type) });
    }
    for (const node of [...theirs, ...stay]) {
      for (const text of node.entry.say ?? []) this.say(node, text);
      for (const { input, unless, if: when, say } of node.entry.lost ?? []) {
        if (when && !this.holds(when, node)) continue;
        const got = input === undefined ? null : node.wires[input] ? { wire: true } : this.input(node, input);
        if (input !== undefined && (nothing(got) || "value" in got && unless && same(unless, got.value))) continue;
        this.say(node, say, got?.value);
      }
    }
    for (const node of stay) this.report.kept.push({ id: node.id, title: node.entry.title ?? node.type });
    for (const node of this.nodes.values()) {                        // the others: only where their wires come from
      if (node.entry?.to) continue;
      for (const [name, wire] of Object.entries(node.wires)) {
        const got = this.wire(wire);
        if (got && "wire" in got) { node.wires[name] = got.wire; continue; }
        delete node.wires[name];
        if (got && "value" in got) { node.values[name] = got.value; node.changed = true; }
      }
    }
  }
}

/** The sockets of a node of ours as it is saved: those for wires, one more where they grow, and the values that a wire brings. */
function sockets(at, def) {
  const list = [];
  for (const input of inputs(def)) {
    if (input.grows) for (let i = 1; i <= (at.grown[input.name] ?? 0) + 1; i++) {
      const { names, prefix = "" } = input.options.template ?? {}, name = names ? names[i - 1] : `${prefix}${i}`;
      if (name) list.push({ name: `${input.name}.${name}`, type: input.grows, link: null });
    } else if (!input.widget) list.push({ name: input.name, type: input.kind, link: null });
  }
  for (const name of Object.keys(at.wires)) if (!list.some(i => i.name === name)) {
    const [head, ...rest] = name.split("."), input = inputs(def).find(i => i.name === head);
    if (input) list.push({ name, type: (rest.length ? Object.values(input.inside ?? {}).flat().find(i => i.name === rest.join(".")) : input)?.kind ?? "*", widget: { name }, link: null });
  }
  return list;
}
const pair = (some, x, y) => [Number(some?.[0] ?? some?.["0"] ?? x), Number(some?.[1] ?? some?.["1"] ?? y)];
/** Its size on the page, roughly: ComfyUI makes it larger if needed, this only keeps the nodes apart. */
function size(at, def, wide) {
  const some = inputs(def).filter(i => i.widget && !i.options.advanced), texts = some.filter(i => i.options.multiline || i.inside).length;
  return [Math.max(300, wide), 50 + 20 * Math.max(sockets(at, def).filter(i => !i.widget).length, def.output.length) + 24 * (some.length + 1) + 160 * texts];
}

/** Changes one graph of a saved workflow. -> where values went: "id name" -> [id, name] */
function convertGraph(raw, table, defs, report, next) {
  const old = (raw.links ?? []).filter(Boolean).map(l => Array.isArray(l) ? { id: l[0], from: l[1], out: l[2], to: l[3], into: l[4], type: l[5], raw: l } : { id: l.id, from: l.origin_id, out: l.origin_slot, to: l.target_id, into: l.target_slot, type: l.type, raw: l });
  const listed = raw.links?.length ? Array.isArray(raw.links[0]) : !raw.inputNode, byId = new Map(raw.nodes.map(n => [n.id, n])), nodes = new Map();
  for (const n of raw.nodes) {
    const v = n.widgets_values, values = {};
    const entry = known(table, n.type);
    if (Array.isArray(v)) (entry?.widgets ? layout(entry, v) : saved(defs[n.type])).forEach((name, i) => { if (name && v[i] != null) values[name] = v[i]; });
    else Object.assign(values, v);
    nodes.set(n.id, { id: n.id, type: n.type, mode: n.mode ?? 0, raw: n, values: { ...values, ...n.widgets_values_named }, wires: {} });
  }
  nodes.set(EXIT, { id: EXIT, type: "", mode: 0, values: {}, wires: {} });
  const slotName = (id, slot) => {
    const n = byId.get(id), entry = n && known(table, n.type), name = n?.outputs?.[slot]?.name;
    return !entry?.to ? slot : Object.hasOwn(entry.outputs ?? {}, name) ? name : Object.keys(entry.outputs ?? {})[slot] ?? name ?? slot;
  };
  for (const l of old) {
    const name = l.to === EXIT ? String(l.into) : byId.get(l.to)?.inputs?.[l.into]?.name;
    if (name !== undefined) nodes.get(l.to).wires[name] = { id: l.from, slot: slotName(l.from, l.out), link: l };
  }
  const graph = new Graph(nodes, table, defs, report, next);
  if (![...nodes.values()].some(n => n.entry)) return graph.trail;
  graph.run();

  const put = [], placed = [];                                       // put: [the node as saved, its values and wires]
  for (const node of nodes.values()) {
    if (node.id === EXIT) continue;
    const near = node.raw;
    if (!node.entry?.to) {
      const text = /Note$/.test(near.type) && table.notes?.find(({ has }) => String(near.widgets_values?.[0] ?? "").includes(has))?.text;
      if (text) { near.widgets_values = [text]; delete near.widgets_values_named; }       // the pack's own note speaks of its own buttons
      if (node.entry) near.mode = 2;                                 // no counterpart: it stays, muted, so that Run works for the rest
      put.push([near, node]); placed.push({ n: near });
    }
    for (const at of [...Object.values(node.ours ?? {}), ...Object.values(graph.shared).filter(s => s.near === node)]) {
      const def = defs[at.type] ?? { input: {}, output: [], output_name: [] }, [x, y] = pair(near.pos, 0, 0), [wide, theirs] = pair(near.size, 200, 100), main = graph.made.get(near.id), high = main ? size(main, defs[main.type] ?? def, wide)[1] : theirs;
      const n = { id: at.id, type: at.type, pos: at.extra ? [x, y + high + 60] : [x, y], size: size(at, def, wide), flags: at.extra ? {} : near.flags ?? {}, order: near.order ?? 0, mode: at.mode,
        inputs: sockets(at, def), outputs: def.output.map((type, i) => ({ name: def.output_name?.[i] ?? type, type, links: [] })), properties: { "Node name for S&R": at.type }, widgets_values: Object.values(at.values) };
      if (!at.extra && near.title && near.title !== near.type && !/MAGI-?2/i.test(near.title)) n.title = near.title;
      if (!at.extra && near.color) Object.assign(n, { color: near.color, bgcolor: near.bgcolor });
      put.push([n, at]); placed.push({ n, moved: true });
    }
  }
  raw.nodes = put.map(([n]) => n);
  for (const [n, node] of put) if (node.changed && Array.isArray(n.widgets_values)) saved(defs[n.type]).forEach((name, i) => { if (name in node.values && i < n.widgets_values.length) n.widgets_values[i] = node.values[name]; });      // values that came by a wire from a node that is gone

  // the wires. Those that nobody touched keep their numbers, because ComfyUI's bends in them are saved by number
  const links = [], all = new Map(raw.nodes.map(n => [n.id, n]));
  let last = Math.max(0, raw.last_link_id ?? 0, raw.state?.lastLinkId ?? 0, ...old.map(l => l.id));
  for (const [n] of put) {
    n.inputs?.forEach(i => { i.link = null; });
    n.outputs?.forEach(o => { o.links = []; });
  }
  for (const [n, node] of [...put, [null, nodes.get(EXIT)]]) for (const [name, wire] of Object.entries(node.wires)) {
    const to = n?.id ?? EXIT, into = n ? n.inputs.findIndex(i => i.name === name) : Number(name), l = wire.link, from = all.get(wire.id);
    if (into < 0) continue;
    const same = l && l.to === to && l.into === into, id = same ? l.id : ++last, type = from?.outputs?.[wire.slot]?.type ?? l?.type ?? "*";
    links.push({ id, from: wire.id, out: wire.slot, to, into, type: table.types?.[type] ?? type, raw: same ? l.raw : null });
    if (n) n.inputs[into].link = id;
    from?.outputs?.[wire.slot]?.links.push(id);
  }
  raw.links = links.map(l => listed ? [l.id, l.from, l.out, l.to, l.into, l.type] : { ...l.raw, id: l.id, origin_id: l.from, origin_slot: l.out, target_id: l.to, target_slot: l.into, type: l.type });
  if (listed) raw.last_link_id = last;
  if (raw.state) raw.state.lastLinkId = last;
  const alive = new Set(links.filter(l => l.raw).map(l => l.id));
  for (const holder of [raw, raw.extra]) {
    if (holder?.linkExtensions) holder.linkExtensions = holder.linkExtensions.filter(e => alive.has(e.id));
    if (holder?.reroutes) {
      const bends = holder.reroutes.map(r => ({ ...r, linkIds: (r.linkIds ?? []).filter(i => alive.has(i)) }));
      const used = new Set(), at = new Map(bends.map(r => [r.id, r]));
      for (let r of bends.filter(r => r.linkIds.length)) while (r && !used.has(r.id)) { used.add(r.id); r = at.get(r.parentId); }
      holder.reroutes = bends.filter(r => used.has(r.id));
    }
  }
  raw.inputs?.forEach((s, i) => { s.linkIds = links.filter(l => l.from === -10 && l.out === i).map(l => l.id); s.type = table.types?.[s.type] ?? s.type; });
  raw.outputs?.forEach((s, i) => { s.linkIds = links.filter(l => l.to === EXIT && l.into === i).map(l => l.id); s.type = table.types?.[s.type] ?? s.type; });
  apart(placed);
  return graph.trail;
}

/** Moves nodes down that a new or higher node would cover. */
function apart(placed) {
  const box = n => [...pair(n.pos, 0, 0), ...(([w, h]) => [w, n.flags?.collapsed ? 0 : h])(pair(n.size, 200, 80))], order = placed.sort((a, b) => box(a.n)[1] - box(b.n)[1]);
  order.forEach((one, i) => {
    for (let tries = 0, hit = true; hit && tries < 50; tries++) {
      const [x, y, w, h] = box(one.n);
      hit = order.slice(0, i).find(other => {
        const [a, b, c, d] = box(other.n);
        return (one.moved || other.moved) && x < a + c && a < x + w && y < b + d + 40 && b < y + h + 40;
      });
      if (hit) { one.n.pos = [x, box(hit.n)[1] + box(hit.n)[3] + 50]; one.moved = true; }
    }
  });
}

/** flow: a saved workflow, or a prompt for the API. tables: the packs. defs: object_info of our nodes and of the others in it.
 *  -> {flow, pack, by, changed: [{id, title, to}], kept: [{id, title}], lines: [{id, title, text, value}]}, or null if nothing in it is known. What comes in stays as it is. */
export function convert(flow, tables, defs) {
  const table = choose(types(flow), tables);
  if (!table) return null;
  const report = { pack: table.pack, by: table.by, changed: [], kept: [], lines: [] }, result = structuredClone(flow);
  if (!Array.isArray(result.nodes)) return { ...report, flow: convertPrompt(result, table, defs, report) };
  let last = Math.max(result.last_node_id ?? 0, result.state?.lastNodeId ?? 0, ...graphs(result).flatMap(g => g.nodes.map(n => Number(n.id) || 0)));
  const next = () => ++last, trails = new Map();
  for (const graph of graphs(result)) trails.set(graph, convertGraph(graph, table, defs, report, next));
  result.last_node_id = last;
  for (const graph of graphs(result)) if (graph.state) graph.state.lastNodeId = last;
  const moved = (trail, [id, name, ...more]) => { const now = trail?.get(`${id} ${name}`); return now ? [typeof id === "string" ? String(now[0]) : now[0], now[1], ...more] : [id, name, ...more]; };
  const inside = new Map((result.definitions?.subgraphs ?? []).map(g => [g.id, trails.get(g)]));
  for (const graph of graphs(result)) for (const n of graph.nodes) {   // wires between the graphs, and values that a subgraph shows outside
    for (const s of [...n.inputs ?? [], ...n.outputs ?? []]) s.type = table.types?.[s.type] ?? s.type;
    if (inside.has(n.type) && Array.isArray(n.properties?.proxyWidgets)) n.properties.proxyWidgets = n.properties.proxyWidgets.map(p => moved(inside.get(n.type), p));
  }
  const shown = result.extra?.linearData;                            // ComfyUI's simple view
  if (Array.isArray(shown?.inputs)) shown.inputs = shown.inputs.map(p => moved(trails.get(result), p));
  return { ...report, flow: result };
}

function convertPrompt(prompt, table, defs, report) {
  const nodes = new Map(), out = {};
  let last = Math.max(0, ...Object.keys(prompt).map(i => parseInt(i.split(":").at(-1), 10) || 0));
  for (const [id, { class_type: type, inputs = {} }] of Object.entries(prompt)) {
    const node = { id, type, mode: 0, values: {}, wires: {} };
    for (const [name, value] of Object.entries(inputs)) {
      const from = Array.isArray(value) && value.length === 2 && prompt[value[0]], entry = from && known(table, from.class_type);
      if (from) node.wires[name] = { id: String(value[0]), slot: entry?.to ? Object.keys(entry.outputs ?? {})[value[1]] ?? value[1] : value[1] };
      else node.values[name] = value;
    }
    nodes.set(id, node);
  }
  const graph = new Graph(nodes, table, defs, report, () => String(++last));
  graph.run();
  const write = ({ type, values, wires }, more) => {
    const { control_after_generate, ...inputs } = values;
    for (const [name, wire] of Object.entries(wires)) inputs[name] = [wire.id, wire.slot];
    return { ...more, class_type: type, inputs };
  };
  for (const node of nodes.values()) if (!node.entry?.to) out[node.id] = node.entry || node.changed || Object.keys(node.wires).length ? write(node, prompt[node.id]) : prompt[node.id];
  for (const at of graph.made.values()) out[at.id] = write(at, { _meta: { title: at.type } });
  return out;
}
