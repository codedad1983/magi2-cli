// Two menus above width and height of 'Empty Latent': a shape and a size, which fill in the numbers. Only the numbers are saved and sent, and the menus always say what the numbers are.
import { app } from "../../scripts/app.js";
import { here } from "./graph.js";
import { say } from "./words.js";

export const SIZES = ["small", "medium", "720p", "1080p"];
export const AREAS = [640 * 368, 896 * 512, 1280 * 720, 1920 * 1088];
const WIDE = {                                                       // in steps of 16, each near to its shape and to the area above
  "16:9": [[640, 368], [896, 512], [1280, 720], [1920, 1088]],
  "7:5": [[560, 400], [720, 512], [1120, 800], [1680, 1200]],
  "4:3": [[576, 432], [768, 576], [1088, 816], [1664, 1248]],
  "21:9": [[736, 320], [1008, 432], [1456, 624], [2208, 944]],
};
const tall = shape => WIDE[shape].map(([w, h]) => [h, w]);
export const SHAPES = {
  "16:9": WIDE["16:9"],
  "9:16 (phone)": tall("16:9"),
  "1:1": [[480, 480], [672, 672], [960, 960], [1440, 1440]],
  "7:5": WIDE["7:5"],
  "4:3": WIDE["4:3"],
  "3:4": tall("4:3"),
  "21:9": WIDE["21:9"],
};
export const OWN = "custom", PICTURE = "as first_frame", MARK = "magi2_shape";

// The width and height for a picture of this size.
export function like(width, height, area) {
  const shape = width / height;
  let best, least = Infinity;
  for (let h = 16; h <= 16384; h += 16)
    for (const w of [Math.floor(h * shape / 16) * 16, Math.ceil(h * shape / 16) * 16]) {
      if (w < 16 || w > 16384) continue;
      const off = 4 * Math.abs(Math.log(w / h / shape)) + Math.abs(Math.log(w * h / area));      // the shape counts more than the area
      if (off < least) [best, least] = [[w, h], off];
    }
  return best;
}

// What the numbers are: [shape, number of the size], or null.
export function known(width, height) {
  for (const [shape, sizes] of Object.entries(SHAPES)) {
    const at = sizes.findIndex(([w, h]) => w === width && h === height);
    if (at >= 0) return [shape, at];
  }
  return null;
}

export const nearest = (width, height) => {
  const off = AREAS.map(area => Math.abs(Math.log(width * height / area)));
  return off.indexOf(Math.min(...off));
};
export const label = ([w, h], at) => `${SIZES[at]}, ${w}×${h}`;

// The size of the picture on first_frame, as far as the page knows it: of the nearest node above that shows one.
function picture(node) {
  let from = node;
  for (let i = 0; i < 20 && from; i++) {
    const slot = i ? from.inputs?.findIndex(x => x.link != null && ["IMAGE", "*"].includes(x.type)) : from.inputs?.findIndex(x => x.name === "first_frame");
    if (slot == null || slot < 0) return null;
    from = from.getInputNode?.(slot);
    const image = from?.imgs?.[0];
    if (image?.naturalWidth) return [image.naturalWidth, image.naturalHeight];
  }
  return null;
}

const following = new Set();

function menus(node) {
  const width = node.widgets?.find(w => w.name === "width"), height = node.widgets?.find(w => w.name === "height");
  if (!width || !height) return;
  const tallness = node.size[1], before = node.computeSize()[1];
  let filling = false, size = 1, own = false;                          // own: custom was chosen, although the numbers have a name
  const menu = (name, tooltip, then) => {
    const w = node.addWidget("combo", name, OWN, value => then(value), { values: [OWN], tooltip, serialize: false });
    w.serialize = false;                                               // takes no place among the saved values
    w.tooltip = tooltip;
    return w;
  };
  const shapeMenu = menu("shape", say("Fills in width and height. as first_frame: the shape of the picture that is connected there."), choose);
  const sizeMenu = menu("size", say("Fills in width and height. Larger shows more detail and takes longer. small is a quick try."), chosen => {
    const at = SIZES.indexOf(String(chosen).split(",")[0]);
    if (at >= 0) size = at;
    if (at >= 0 && follows() && !picture(node)) fill(like(width.value, height.value, AREAS[at]));      // the picture isn't known yet: the shape stays
    choose(shapeMenu.value === OWN && at >= 0 ? "16:9" : shapeMenu.value);
  });
  node.widgets.unshift(...node.widgets.splice(-2, 2));                // to the top

  const wired = name => node.inputs?.some(x => (x.widget?.name === name || x.name === name) && x.link != null);
  const fixed = () => wired("width") || wired("height");
  const follows = () => node.properties?.[MARK] === "picture" && !fixed() && wired("first_frame");

  function fill([w, h]) {
    if (width.value === w && height.value === h) return;
    filling = true;
    try {
      for (const [widget, value] of [[width, w], [height, h]]) {
        widget.value = value;
        widget.callback?.(value, app.canvas, node);                    // whoever listens to the number hears it, such as Time Estimate
      }
    } finally {
      filling = false;
    }
    node.graph?.setDirtyCanvas?.(true, true);
  }
  function choose(shape) {
    node.properties ??= {};
    if (shape === PICTURE) node.properties[MARK] = "picture";
    else delete node.properties[MARK];
    own = shape === OWN;
    if (SHAPES[shape] && !fixed()) fill(SHAPES[shape][size]);
    show();
  }
  function put(widget, values, value) {
    if (String(widget.options.values) !== String(values)) widget.options.values = values;
    if (widget.value !== value) widget.value = value;
  }
  function show() {
    const shapes = [...Object.keys(SHAPES), ...(wired("first_frame") ? [PICTURE] : []), OWN];
    if (follows()) {
      const seen = picture(node), sizes = seen && AREAS.map(area => like(...seen, area));
      if (sizes) fill(sizes[size]);
      const names = sizes ? sizes.map(label) : SIZES;
      put(shapeMenu, shapes, PICTURE);
      put(sizeMenu, names, names[size]);
      following.add(node);
      return;
    }
    following.delete(node);
    const found = fixed() || own ? null : known(width.value, height.value);
    if (found) size = found[1];
    const names = SHAPES[found?.[0] ?? "16:9"].map(label);
    put(shapeMenu, shapes, found?.[0] ?? OWN);
    put(sizeMenu, found ? names : [...names, OWN], found ? names[size] : OWN);
  }

  for (const widget of [width, height]) {
    const theirs = widget.callback;
    widget.callback = function () {
      const result = theirs?.apply(this, arguments);
      if (!filling) {                                                  // typed
        own = false;
        delete node.properties?.[MARK];
        show();
      }
      return result;
    };
  }
  const wrap = (name, then) => {
    const own = node[name];
    node[name] = function () {
      const result = own?.apply(this, arguments);
      then.apply(this, arguments);
      return result;
    };
  };
  wrap("onConfigure", () => {                                          // loaded, copied or undone
    own = false;
    size = nearest(width.value, height.value);
    show();
  });
  wrap("onConnectionsChange", () => show());
  wrap("onSerialize", saved => {                                       // older pages leave a hole in the saved values where a widget isn't saved
    if (Array.isArray(saved?.widgets_values)) saved.widgets_values = saved.widgets_values.filter(() => true);
  });
  wrap("onRemoved", () => following.delete(node));
  wrap("onAdded", () => show());
  node.magi2Shape = show;
  show();
  node.setSize([node.size[0], tallness + node.computeSize()[1] - before]);
}

app.registerExtension({
  name: "MAGI2Home.Shapes",
  nodeCreated(node) {
    if (node.comfyClass !== "MAGI2HomeEmptyLatent") return;
    try {
      menus(node);
    } catch (e) {
      console.warn("MAGI-2 Home: no menus for shape and size.", e);
    }
  },
  setup() {
    setInterval(() => { for (const node of here(following)) node.magi2Shape(); }, 1000);      // another picture may be chosen at any time
  },
});
