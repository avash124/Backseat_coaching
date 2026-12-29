// The page for correcting frames. Loaded after common.js.
//
// Boxes are kept as the server sent them, [centre x, centre y, width, height] from 0 to 1, and
// only a box that the person changes gets new numbers. Every edit replaces the frame's list of
// boxes, so a step of the undo history is the old list itself.
"use strict";

const COLORS = { player: "#4cc9f0", referee: "#ff5fd2", basketball: "#ffd23f" };
const TAGS = { referee: "REF", basketball: "BALL" };
const IDLE_MS = 60_000; // a longer pause doesn't count as work
const LOOK_MS = 250; // a frame can't be confirmed before it was on screen this long
const PRELOAD = 4;
const CLICK_PX = 4; // a smaller move of the mouse is a click
const MIN_BOX = 3; // picture pixels
const REACH = 4; // how near an edge the mouse takes hold of it, in screen pixels
const REACH_SELECTED = 11;
const MAX_ZOOM = 16;
const RETRY_MS = 2000;
const TAB_ID = crypto.randomUUID();

const $ = (id) => document.getElementById(id);
const canvas = $("picture");

let batch = null;
let at = 0; // the frame on screen, as a place in batch.frames
let picture = null; // its ImageBitmap, once loaded
let shownAt = 0;
let opened = 0; // counts calls of open(), so that an overtaken one stops
let view = { scale: 1, x: 0, y: 0 }; // screen = x + picture * scale
let whole = true; // the whole picture is in view, also after the window changes its size
let selected = -1; // places in the frame's boxes, or -1
let tabbed = -1; // where Tab goes on from after a delete
let mouse = null;
let resting = null; // where the mouse was when something else chose the box; it points again once moved
let drag = null;
let hidden = false;
let showFiltered = false;
let replay = null;
let nextClass = 0; // for the next new box only, then it is a player again
let messageTimer = 0;
let lastActive = performance.now();

const current = () => batch.frames[at];
const clamp = (value, low, high) => Math.min(high, Math.max(low, value));

// ------------------------------------------------------------------ boxes

const toPixels = ([cx, cy, w, h]) => ({
  x1: (cx - w / 2) * picture.width,
  y1: (cy - h / 2) * picture.height,
  x2: (cx + w / 2) * picture.width,
  y2: (cy + h / 2) * picture.height,
});

const fromPixels = ({ x1, y1, x2, y2 }) => [
  (x1 + x2) / 2 / picture.width,
  (y1 + y2) / 2 / picture.height,
  (x2 - x1) / picture.width,
  (y2 - y1) / picture.height,
];

const toScreen = (r) => ({
  x1: view.x + r.x1 * view.scale,
  y1: view.y + r.y1 * view.scale,
  x2: view.x + r.x2 * view.scale,
  y2: view.y + r.y2 * view.scale,
});

const toPicture = (p) => ({
  x: clamp((p.x - view.x) / view.scale, 0, picture.width),
  y: clamp((p.y - view.y) / view.scale, 0, picture.height),
});

const area = (r) => (r.x2 - r.x1) * (r.y2 - r.y1);
const contains = (r, p, margin = 0) =>
  p.x > r.x1 - margin && p.x < r.x2 + margin && p.y > r.y1 - margin && p.y < r.y2 + margin;

function iou(a, b) {
  const w = Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1);
  const h = Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1);
  if (w <= 0 || h <= 0) return 0;
  return (w * h) / (area(a) + area(b) - w * h);
}

function moved(r, dx, dy) {
  dx = clamp(dx, -r.x1, picture.width - r.x2);
  dy = clamp(dy, -r.y1, picture.height - r.y2);
  return { x1: r.x1 + dx, y1: r.y1 + dy, x2: r.x2 + dx, y2: r.y2 + dy };
}

/** `edges` holds the names of the sides that move, for example {x1: true, y2: true}. */
function resized(r, edges, dx, dy) {
  const out = { ...r };
  if (edges.x1) out.x1 = clamp(r.x1 + dx, 0, r.x2 - MIN_BOX);
  if (edges.x2) out.x2 = clamp(r.x2 + dx, r.x1 + MIN_BOX, picture.width);
  if (edges.y1) out.y1 = clamp(r.y1 + dy, 0, r.y2 - MIN_BOX);
  if (edges.y2) out.y2 = clamp(r.y2 + dy, r.y1 + MIN_BOX, picture.height);
  return out;
}

/** What the model said about a box: {cls, box, score, doubts}, or null for a drawn one. */
const suggestion = (box) => (box.from === null ? null : current().suggestions[box.from]);

/** Doubtful, and the person hasn't changed it. */
function isUnsure(box) {
  const model = suggestion(box);
  return Boolean(model?.doubts.length) && model.cls === box.cls && `${model.box}` === `${box.box}`;
}

const percent = (score) => `${Math.round(score * 100)}%`;

function inView(index) {
  if (index < 0) return false;
  const r = toScreen(toPixels(current().boxes[index].box));
  return r.x2 > 0 && r.y2 > 0 && r.x1 < canvas.clientWidth && r.y1 < canvas.clientHeight;
}

/** The box under the mouse, or -1. Among several the selected one, otherwise the smallest. */
function pointed() {
  if (!mouse || resting) return -1;
  const boxes = under(mouse);
  return boxes.includes(selected) ? selected : (grab(mouse)?.index ?? boxes[0] ?? -1);
}

/**
 * The box that keys act on, or -1. It is also the one drawn highlighted. The last thing the
 * person did decides: pointing at a box, or selecting one with Tab, a click or a drag. Never a
 * box that can't be seen, because nobody would notice what happened to it.
 */
const target = () =>
  (picture && !hidden ? [pointed(), selected].find(inView) : undefined) ?? -1;

/** Selects a box, or none with -1. The mouse doesn't point at another one until it moves. */
function select(index) {
  selected = index;
  resting = mouse;
}

// ------------------------------------------------------------------ editing

/** Replaces the frame's boxes. Edits of the same `kind` in a row are one step for undo. */
function edit(boxes, kind = "") {
  const frame = current();
  const now = performance.now();
  const goesOn = kind && kind === frame.lastEdit?.kind && now - frame.lastEdit.at < 1000;
  if (!goesOn) frame.undo.push({ boxes: frame.boxes, confirmed: frame.confirmed });
  frame.lastEdit = { kind, at: now };
  frame.redo = [];
  frame.boxes = boxes;
  frame.confirmed = false;
  say("");
  save(frame);
}

function setBox(index, change, kind) {
  edit(current().boxes.map((box, i) => (i === index ? { ...box, ...change } : box)), kind);
}

function step(from, to) {
  const frame = current();
  if (!frame[from].length) return;
  frame[to].push({ boxes: frame.boxes, confirmed: frame.confirmed });
  Object.assign(frame, frame[from].pop());
  frame.lastEdit = null;
  selected = -1;
  save(frame);
}

function setClass(cls) {
  if (replay) return;
  if (cls >= batch.classes.length) return;
  const index = target();
  if (index < 0) nextClass = cls;
  else if (current().boxes[index].cls !== cls) setBox(index, { cls });
}

function remove() {
  const index = target();
  if (index < 0) return;
  tabbed = tabOrder().indexOf(index) - 1;
  select(-1); // a second press must not delete what lies underneath
  edit(current().boxes.filter((_, i) => i !== index));
}

function nudge(event, dx, dy) {
  const index = target();
  if (index < 0) return;
  select(index); // it may move away from under the mouse
  const r = toPixels(current().boxes[selected].box);
  const far = event.shiftKey ? 10 : 1;
  const next = event.ctrlKey || event.metaKey
    ? resized(r, { x2: dx !== 0, y2: dy !== 0 }, dx * far, dy * far)
    : moved(r, dx * far, dy * far);
  setBox(selected, { box: fromPixels(next) }, `nudge ${selected}`);
}

/** Unsure boxes first, then from left to right. Edits don't change the order. */
function tabOrder() {
  const { boxes } = current();
  const key = (i) => {
    const model = suggestion(boxes[i]);
    return (model?.doubts.length ? 0 : 1) + (model ?? boxes[i]).box[0];
  };
  return boxes.map((_, i) => i).sort((a, b) => key(a) - key(b));
}

function selectNext(direction) {
  const order = tabOrder();
  if (!order.length) return;
  let place = selected >= 0 ? order.indexOf(selected) : tabbed;
  if (selected < 0 && direction < 0) place += 1;
  select(order[(place + direction + order.length) % order.length]);
  tabbed = order.indexOf(selected);
  const r = toScreen(toPixels(current().boxes[selected].box));
  const centre = { x: (r.x1 + r.x2) / 2, y: (r.y1 + r.y2) / 2 };
  if (!contains({ x1: 0, y1: 0, x2: canvas.clientWidth, y2: canvas.clientHeight }, centre)) {
    view.x += canvas.clientWidth / 2 - centre.x;
    view.y += canvas.clientHeight / 2 - centre.y;
    keepInView();
  }
}

// ------------------------------------------------------------------ saving

const unsaved = new Set();
let sending = false;
let problem = ""; // goes away with the next save that works
let refused = ""; // stays until the page is loaded again

function save(frame) {
  unsaved.add(frame);
  render();
  send();
}

/** One save at a time, always with the frame's latest state. Repeats until the server has it. */
async function send() {
  if (sending) return;
  sending = true;
  while (unsaved.size) {
    const [frame] = unsaved;
    unsaved.delete(frame);
    const { stem, rev, boxes, confirmed, seconds } = frame;
    try {
      const reply = await apiPost("save", { stem, rev, boxes, confirmed, seconds, tab: TAB_ID });
      frame.rev = reply.rev;
      batch.seconds_left = reply.seconds_left;
      if (reply.notice && !unsaved.has(frame)) {
        frame.confirmed = false;
        say(reply.notice);
      }
      problem = "";
    } catch (error) {
      if (error.status === 400) {
        // Sending it again can't help. Usually another tab has a newer version of this frame.
        refused = `Not saved. ${error.message}`;
      } else {
        unsaved.add(frame);
        problem = `Not saved yet, trying again. ${error.message}`;
        render();
        await new Promise((done) => setTimeout(done, RETRY_MS));
      }
    }
    render();
  }
  sending = false;
  render();
}

addEventListener("beforeunload", (event) => {
  if (unsaved.size || sending) event.preventDefault();
});

// ------------------------------------------------------------------ moving through the frames

const pictures = new Map(); // stem: promise of an ImageBitmap

function load(stem) {
  if (!pictures.has(stem)) {
    // An ImageBitmap is already decoded, so the next frame is on screen at once.
    const ready = fetch(`/api/image?stem=${encodeURIComponent(stem)}`)
      .then((response) => response.blob())
      .then((blob) => createImageBitmap(blob));
    ready.catch(() => pictures.delete(stem));
    pictures.set(stem, ready);
  }
  return pictures.get(stem);
}

/** Places of open frames after this one, then from the start. */
function openFrames() {
  const { frames } = batch;
  const places = frames.map((_, i) => (at + 1 + i) % frames.length);
  return places.filter((i) => !frames[i].confirmed);
}

async function open(place) {
  stopReplay();
  at = clamp(place, 0, batch.frames.length - 1);
  const frame = current();
  const turn = ++opened;
  picture = drag = null;
  showFiltered = false;
  select(-1);
  tabbed = -1;
  nextClass = 0;
  whole = true;
  say("");
  const near = [at, ...openFrames().slice(0, PRELOAD), at + 1, at - 1]
    .map((i) => batch.frames[i]?.stem)
    .filter(Boolean);
  for (const [stem, ready] of pictures) {
    if (near.includes(stem)) continue;
    pictures.delete(stem);
    ready.then((image) => image.close(), () => {}); // 8 MB each, and freed late otherwise
  }
  render();
  for (;;) {
    const image = await load(frame.stem).catch(() => null);
    if (turn !== opened) return;
    if (image) {
      picture = image;
      break;
    }
    say("This picture can't be loaded. Trying again.");
    await new Promise((done) => setTimeout(done, RETRY_MS));
    if (turn !== opened) return;
  }
  shownAt = performance.now();
  say(frame.blind && !frame.confirmed
    ? "Blind frame: no suggestions, on purpose. Draw every box yourself."
    : "", 6000);
  for (const stem of near) load(stem).catch(() => {});
  render();
}

function confirm() {
  const frame = current();
  if (!picture) return;
  if (performance.now() - shownAt < LOOK_MS) {
    shownAt = performance.now(); // so that a third quick press doesn't count either
    return;
  }
  if (!frame.confirmed) {
    if (!frame.boxes.length && !frame.emptyIsRight) {
      frame.emptyIsRight = true;
      say("No boxes on this frame. If there is really nobody to mark, confirm again.");
      return;
    }
    frame.confirmed = true;
    frame.lastEdit = null;
    save(frame);
  }
  const [next] = openFrames();
  if (next === undefined) {
    say("All frames are confirmed. The labels are in the batch's folder, in corrected/.");
  } else {
    open(next);
  }
}

function reopen() {
  const frame = current();
  if (!frame.confirmed) return;
  frame.confirmed = false;
  save(frame);
}

// ------------------------------------------------------------------ zoom

const wholeScale = () => Math.min(
  canvas.clientWidth / picture.width, canvas.clientHeight / picture.height,
);

function keepInView() {
  const place = (offset, size, room) =>
    size <= room ? (room - size) / 2 : clamp(offset, room - size, 0);
  view.x = place(view.x, picture.width * view.scale, canvas.clientWidth);
  view.y = place(view.y, picture.height * view.scale, canvas.clientHeight);
}

function zoom(factor, point) {
  const scale = clamp(view.scale * factor, wholeScale(), MAX_ZOOM);
  view.x = point.x - ((point.x - view.x) * scale) / view.scale;
  view.y = point.y - ((point.y - view.y) * scale) / view.scale;
  view.scale = scale;
  whole = scale <= wholeScale() * 1.001;
  keepInView();
}

function zoomHere() {
  if (!whole) {
    whole = true;
    return;
  }
  let point = mouse ?? { x: canvas.clientWidth / 2, y: canvas.clientHeight / 2 };
  let factor = 3;
  const onBox = selected >= 0 && target() === selected;
  if (onBox) {
    const r = toScreen(toPixels(current().boxes[selected].box));
    point = { x: (r.x1 + r.x2) / 2, y: (r.y1 + r.y2) / 2 };
    factor = clamp(canvas.clientHeight / 3 / (r.y2 - r.y1), 1.5, 8);
  }
  zoom(factor, point);
  if (onBox) {
    view.x += canvas.clientWidth / 2 - point.x;
    view.y += canvas.clientHeight / 2 - point.y;
    keepInView();
  }
}

// ------------------------------------------------------------------ keys

function stopReplay() {
  if (!replay) return;
  clearInterval(replay.timer);
  replay.bitmap?.close();
  replay = null;
  shownAt = performance.now();
  render();
}

async function toggleReplay() {
  if (replay) return stopReplay();
  if (!picture || drag || !current().offsets) return;
  const clip = { index: 0 };
  replay = clip;
  select(-1);
  say("");
  render();
  try {
    const response = await fetch(`/api/replay?stem=${encodeURIComponent(current().stem)}`);
    if (!response.ok) throw new Error();
    const bitmap = await createImageBitmap(await response.blob());
    if (replay !== clip) return bitmap.close();
    clip.bitmap = bitmap;
    if (bitmap.height !== picture.height * current().offsets.length || bitmap.width !== picture.width) {
      throw new Error();
    }
    render();
    clip.timer = setInterval(() => {
      if (replay !== clip) return;
      if (++clip.index === current().offsets.length) return stopReplay();
      render();
    }, 125);
  } catch {
    if (replay !== clip) return;
    stopReplay();
    say("Replay unavailable. Check the source video.", 3000);
  }
}

function focusBall() {
  if (!picture || !current().offsets || drag || replay) return;
  if (!whole) {
    whole = true;
    return render();
  }
  const index = current().boxes.findIndex((box) => box.cls === 2);
  const box = current().boxes[index];
  if (!box && !current().ball_hint) return say("No ball location. Press M to replay.", 2500);
  select(index);
  const [x, y] = box
    ? [box.box[0] * picture.width, box.box[1] * picture.height]
    : current().ball_hint;
  whole = false;
  view.scale = clamp(wholeScale() * 4, wholeScale(), MAX_ZOOM);
  view.x = canvas.clientWidth / 2 - x * view.scale;
  view.y = canvas.clientHeight / 2 - y * view.scale;
  render();
}

for (const [id, action] of [["replay", toggleReplay], ["focusBall", focusBall]]) {
  $(id).addEventListener("mousedown", (event) => event.preventDefault());
  $(id).addEventListener("click", () => {
    $(id).blur();
    action();
  });
}

const KEYS = {
  m: toggleReplay,
  f: focusBall,
  " ": confirm,
  Enter: (event) => (event.shiftKey ? reopen() : confirm()),
  q: () => open(at - 1),
  e: () => open(at + 1),
  Tab: (event) => selectNext(event.shiftKey ? -1 : 1),
  x: remove,
  Delete: remove,
  1: () => setClass(0),
  2: () => setClass(1),
  3: () => setClass(2),
  p: () => setClass(0),
  r: () => setClass(1),
  b: () => setClass(2),
  ArrowLeft: (event) => nudge(event, -1, 0),
  ArrowRight: (event) => nudge(event, 1, 0),
  ArrowUp: (event) => nudge(event, 0, -1),
  ArrowDown: (event) => nudge(event, 0, 1),
  h: () => (hidden = true),
  v: () => {
    if (!current().filtered?.length) return;
    showFiltered = !showFiltered;
    say(showFiltered ? "Click a dashed box to add it. V hides filtered boxes." : "", 2500);
  },
  z: zoomHere,
  0: () => (whole = true),
  Escape: () => (selected = -1, resting = null), // the mouse points again at once
};
const COMMANDS = {
  z: (event) => (event.shiftKey ? step("redo", "undo") : step("undo", "redo")),
  y: () => step("redo", "undo"),
  ArrowLeft: KEYS.ArrowLeft,
  ArrowRight: KEYS.ArrowRight,
  ArrowUp: KEYS.ArrowUp,
  ArrowDown: KEYS.ArrowDown,
};
const REPEATING = new Set(["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "Tab", "z", "y"]);

addEventListener("keydown", (event) => {
  if (!batch || isTyping(event) || event.altKey) return;
  const key = keyName(event);
  if (replay) {
    event.preventDefault();
    if (!event.repeat && (key === "m" || key === "Escape")) stopReplay();
    return;
  }
  const command = event.ctrlKey || event.metaKey;
  const act = (command ? COMMANDS : KEYS)[key];
  if (!act) return;
  event.preventDefault();
  active();
  if (event.repeat && !(REPEATING.has(key) && (command || key !== "z"))) return;
  if (drag) {
    if (key === "Escape") drag = null;
  } else if (picture || key === "q" || key === "e") {
    act(event);
  }
  render();
});

addEventListener("keyup", (event) => {
  if (keyName(event) === "h") hidden = false;
  render();
});

addEventListener("blur", () => {
  hidden = false;
  render();
});

/** Adds the time since the last sign of life to the frame on screen. */
function active() {
  const now = performance.now();
  if (now - lastActive <= IDLE_MS) current().seconds += (now - lastActive) / 1000;
  lastActive = now;
}

// ------------------------------------------------------------------ mouse

/** What a press at this place would take hold of: {index, edges}, {index, middle} or null. */
function grab(p) {
  const { boxes } = current();
  const rects = boxes.map((box) => toScreen(toPixels(box.box)));
  const order = rects.map((_, i) => i).sort((a, b) => area(rects[a]) - area(rects[b]));
  if (selected >= 0) order.unshift(...order.splice(order.indexOf(selected), 1));
  for (const index of order) {
    const r = rects[index];
    const reach = index === selected ? REACH_SELECTED : REACH;
    if (!contains(r, p, reach)) continue;
    const [w, h] = [r.x2 - r.x1, r.y2 - r.y1];
    if (index === selected) {
      const middle = Math.hypot(p.x - (r.x1 + r.x2) / 2, p.y - (r.y1 + r.y2) / 2);
      if (middle < Math.min(9, w / 3, h / 3)) return { index, middle: true };
    }
    // Inside a small box, less than a quarter of it belongs to each edge.
    const [inX, inY] = [Math.min(reach, w / 4), Math.min(reach, h / 4)];
    const edges = {};
    if (p.x < r.x1 + inX) edges.x1 = true;
    else if (p.x > r.x2 - inX) edges.x2 = true;
    if (p.y < r.y1 + inY) edges.y1 = true;
    else if (p.y > r.y2 - inY) edges.y2 = true;
    if (Object.keys(edges).length) return { index, edges };
  }
  return null;
}

/** Boxes under a point, the smallest first. */
function under(p) {
  const rects = current().boxes.map((box) => toScreen(toPixels(box.box)));
  return rects
    .map((_, i) => i)
    .filter((i) => contains(rects[i], p))
    .sort((a, b) => area(rects[a]) - area(rects[b]));
}

function cursor(grabbed) {
  if (!grabbed) return "crosshair";
  if (grabbed.middle) return "move";
  const { x1, y1, x2, y2 } = grabbed.edges;
  if ((x1 && y1) || (x2 && y2)) return "nwse-resize";
  if ((x1 && y2) || (x2 && y1)) return "nesw-resize";
  return x1 || x2 ? "ew-resize" : "ns-resize";
}

const place = (event) => {
  const r = canvas.getBoundingClientRect();
  return { x: event.clientX - r.x, y: event.clientY - r.y };
};

canvas.addEventListener("pointerdown", (event) => {
  event.preventDefault();
  if (replay) return stopReplay();
  document.activeElement?.blur();
  if (!picture || drag) return;
  active();
  mouse = place(event);
  const start = mouse;
  if (event.button !== 0) {
    drag = { kind: "pan", start, view: { ...view } };
  } else {
    const grabbed = event.shiftKey || hidden ? null : grab(mouse);
    const kind = !grabbed ? "draw" : grabbed.middle ? "move" : "resize";
    const from = grabbed && toPixels(current().boxes[grabbed.index].box);
    drag = { kind, start, ...grabbed, from, corner: toPicture(mouse), rect: null };
  }
  canvas.setPointerCapture(event.pointerId);
  render();
});

canvas.addEventListener("pointermove", (event) => {
  if (!picture) return;
  active();
  mouse = place(event);
  if (resting && Math.hypot(mouse.x - resting.x, mouse.y - resting.y) >= CLICK_PX) resting = null;
  if (drag) follow();
  else showCursor(event.shiftKey);
  render();
});

function showCursor(shift) {
  canvas.style.cursor = cursor(shift || hidden ? null : grab(mouse));
}

function follow() {
  const [dx, dy] = [mouse.x - drag.start.x, mouse.y - drag.start.y];
  // An edge or the middle dot follows at once: a pixel or two is a usual correction.
  const free = drag.kind === "draw" || drag.kind === "pan";
  if (free && !drag.started && Math.hypot(dx, dy) < CLICK_PX) return;
  drag.started = true;
  if (drag.kind === "pan") {
    view.x = drag.view.x + dx;
    view.y = drag.view.y + dy;
    keepInView();
  } else if (drag.kind === "draw") {
    const p = toPicture(mouse);
    const { corner } = drag;
    drag.rect = {
      x1: Math.min(p.x, corner.x),
      y1: Math.min(p.y, corner.y),
      x2: Math.max(p.x, corner.x),
      y2: Math.max(p.y, corner.y),
    };
  } else {
    const [px, py] = [dx / view.scale, dy / view.scale];
    drag.rect =
      drag.kind === "move" ? moved(drag.from, px, py) : resized(drag.from, drag.edges, px, py);
  }
}

canvas.addEventListener("pointerup", (event) => {
  if (!drag) return;
  active();
  const { kind, index, rect, start } = drag;
  drag = null;
  if (kind === "pan") {
    showCursor(event.shiftKey);
    return render();
  }
  const stayed = kind !== "draw" && mouse.x === start.x && mouse.y === start.y;
  if ((!rect || stayed) && showFiltered && !hidden && !event.shiftKey) {
    const restore = filteredRects().filter((r) => contains(r, toPicture(start)))
      .sort((a, b) => area(a) - area(b))[0];
    if (restore) {
      edit([...current().boxes, { cls: 0, box: fromPixels(restore), from: null }]);
      select(current().boxes.length - 1);
      nextClass = 0;
      showFiltered = false;
      say("Player added. R changes the selected box to referee.", 2500);
      return render();
    }
  }
  if (!rect || stayed) {
    // A click. Another click on the same spot reaches the box underneath.
    const boxes = under(start);
    select(boxes.length ? boxes[(boxes.indexOf(selected) + 1) % boxes.length] : (index ?? -1));
  } else if (kind !== "draw") {
    select(index);
    setBox(index, { box: fromPixels(rect) });
  } else if (rect.x2 - rect.x1 >= MIN_BOX && rect.y2 - rect.y1 >= MIN_BOX) {
    edit([...current().boxes, { cls: nextClass, box: fromPixels(rect), from: null }]);
    select(current().boxes.length - 1);
    nextClass = 0;
  }
  showCursor(event.shiftKey);
  render();
});

canvas.addEventListener("pointercancel", () => {
  drag = null;
  render();
});

canvas.addEventListener("pointerleave", () => {
  if (drag) return;
  mouse = resting = null;
  render();
});

canvas.addEventListener("contextmenu", (event) => event.preventDefault());

canvas.addEventListener("wheel", (event) => {
  event.preventDefault();
  if (!picture || drag) return;
  active();
  mouse = place(event);
  const pixels = event.deltaY * (event.deltaMode === 1 ? 33 : 1);
  zoom(Math.exp(-pixels * (event.ctrlKey ? 0.01 : 0.002)), mouse);
  showCursor(event.shiftKey);
  render();
}, { passive: false });

// ------------------------------------------------------------------ drawing

let waiting = false;
function render() {
  if (waiting) return;
  waiting = true;
  requestAnimationFrame(() => {
    waiting = false;
    if (!batch) return;
    if (picture) {
      if (whole) view.scale = wholeScale();
      keepInView();
    }
    drawPicture();
    drawStrip();
    drawPanel();
  });
}

/** The canvas ready to be drawn on in screen pixels, cleared. */
function fresh(element) {
  const ratio = devicePixelRatio;
  const [w, h] = [element.clientWidth, element.clientHeight];
  if (element.width !== Math.round(w * ratio) || element.height !== Math.round(h * ratio)) {
    element.width = Math.round(w * ratio);
    element.height = Math.round(h * ratio);
  }
  const ctx = element.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return ctx;
}

const rectOf = (i) => (drag?.rect && drag.index === i ? drag.rect : toPixels(current().boxes[i].box));

function filteredRects() {
  return (current().filtered ?? []).map(toPixels).filter((rect) =>
    !current().boxes.some((box) => iou(rect, toPixels(box.box)) >= 0.8));
}

function drawPicture() {
  const ctx = fresh(canvas);
  if (!picture) return;
  ctx.imageSmoothingEnabled = view.scale < 3;
  ctx.imageSmoothingQuality = "high";
  if (replay?.bitmap) {
    ctx.drawImage(replay.bitmap, 0, replay.index * picture.height, picture.width, picture.height,
      view.x, view.y, picture.width * view.scale, picture.height * view.scale);
    return;
  }
  ctx.drawImage(picture, view.x, view.y,
    picture.width * view.scale, picture.height * view.scale);
  if (hidden) return;

  const { boxes } = current();
  const rects = boxes.map((_, i) => rectOf(i));
  const focus = drag?.index ?? (drag?.kind === "draw" ? -1 : target());
  boxes.forEach((box, i) => {
    if (i !== focus) drawBox(ctx, box, rects, i, focus);
  });
  if (focus >= 0) drawBox(ctx, boxes[focus], rects, focus, focus);
  if (current().ball_hint && !boxes.some((box) => box.cls === 2)) {
    const [x, y] = current().ball_hint;
    ctx.save();
    ctx.beginPath();
    ctx.setLineDash([5, 5]);
    ctx.strokeStyle = COLORS.basketball;
    ctx.lineWidth = 2;
    ctx.arc(view.x + x * view.scale, view.y + y * view.scale, 16 * view.scale, 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();
  }
  if (showFiltered) {
    for (const rect of filteredRects()) outline(ctx, toScreen(rect), "#ff912b", 2, [6, 4]);
  }
  if (drag?.kind === "draw" && drag.rect) {
    outline(ctx, toScreen(drag.rect), COLORS[batch.classes[nextClass]], 1.5);
  }
  if (!drag && mouse && canvas.style.cursor === "crosshair") guides(ctx);
  if (drag?.rect && view.scale < 4) loupe(ctx);
}

function outline(ctx, r, color, width, dash = []) {
  const [x, y, w, h] = [r.x1, r.y1, r.x2 - r.x1, r.y2 - r.y1];
  ctx.setLineDash([]);
  ctx.strokeStyle = "rgb(0 0 0 / 55%)";
  ctx.lineWidth = width + 2;
  ctx.strokeRect(x, y, w, h);
  ctx.setLineDash(dash);
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.strokeRect(x, y, w, h);
  ctx.setLineDash([]);
}

function drawBox(ctx, box, rects, index, focus) {
  const focused = index === focus;
  const r = toScreen(rects[index]);
  const name = batch.classes[box.cls];
  const color = COLORS[name];
  const unsure = isUnsure(box);
  outline(ctx, r, color, focused ? 2.5 : 1.5, unsure && !focused ? [5, 4] : []);

  const twins = rects.map((_, i) => i).filter((i) => i !== index && iou(rects[i], rects[index]) > 0.7);
  if (!focused && twins.some((i) => i > index || i === focus)) return; // the upper one is tagged
  const twin = twins.length > 0;
  const score = suggestion(box)?.score;
  const tag = [TAGS[name], unsure && (score == null ? "?" : percent(score)), twin && "2 boxes"];
  const text = tag.filter(Boolean).join(" ");
  if (text) {
    ctx.font = "600 11px system-ui, sans-serif";
    const width = ctx.measureText(text).width + 6;
    const y = r.y1 >= 16 ? r.y1 - 16 : r.y2 + 2;
    ctx.fillStyle = "rgb(16 18 20 / 80%)";
    ctx.fillRect(r.x1 - 1, y, width, 14);
    ctx.fillStyle = twin ? "#ff7b72" : color;
    ctx.fillText(text, r.x1 + 2, y + 11);
  }
  if (!focused || index !== selected || drag) return;
  ctx.fillStyle = "#fff";
  const [mx, my] = [(r.x1 + r.x2) / 2, (r.y1 + r.y2) / 2];
  for (const x of [r.x1, mx, r.x2]) {
    for (const y of [r.y1, my, r.y2]) {
      if (x === mx && y === my) continue;
      ctx.fillRect(x - 2.5, y - 2.5, 5, 5);
    }
  }
  ctx.beginPath();
  ctx.arc(mx, my, Math.min(4, (r.x2 - r.x1) / 4), 0, 2 * Math.PI);
  ctx.fill();
}

/** Faint lines through the mouse, to start a new box at the top of a head and an elbow. */
function guides(ctx) {
  ctx.strokeStyle = "rgb(255 255 255 / 28%)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(mouse.x, 0);
  ctx.lineTo(mouse.x, canvas.clientHeight);
  ctx.moveTo(0, mouse.y);
  ctx.lineTo(canvas.clientWidth, mouse.y);
  ctx.stroke();
}

/** The picture around `centre` magnified into a rectangle of `ctx`, with the rects given. */
function magnify(ctx, x, y, w, h, centre, scale, outlines) {
  ctx.save();
  ctx.beginPath();
  ctx.rect(x, y, w, h);
  ctx.clip();
  ctx.fillStyle = "#101214";
  ctx.fillRect(x, y, w, h);
  ctx.translate(x + w / 2 - centre.x * scale, y + h / 2 - centre.y * scale);
  ctx.imageSmoothingEnabled = scale < 6;
  ctx.drawImage(picture, 0, 0, picture.width * scale, picture.height * scale);
  for (const [r, color] of outlines) {
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.5;
    ctx.strokeRect(r.x1 * scale, r.y1 * scale, (r.x2 - r.x1) * scale, (r.y2 - r.y1) * scale);
  }
  ctx.restore();
}

/** Beside the mouse while a box is drawn or changed, away from the box. */
function loupe(ctx) {
  const size = 150;
  const gap = 28;
  const r = toScreen(drag.rect);
  const right = mouse.x >= (r.x1 + r.x2) / 2;
  let x = right ? mouse.x + gap : mouse.x - gap - size;
  if (x + size > canvas.clientWidth) x = Math.min(r.x1, mouse.x) - gap - size;
  if (x < 0) x = Math.max(r.x2, mouse.x) + gap;
  const y = clamp(mouse.y - size / 2, 0, canvas.clientHeight - size);
  const cls = drag.kind === "draw" ? nextClass : current().boxes[drag.index].cls;
  magnify(ctx, x, y, size, size, toPicture(mouse), Math.max(4, view.scale * 2),
    [[drag.rect, COLORS[batch.classes[cls]]]]);
  ctx.strokeStyle = "rgb(255 255 255 / 60%)";
  ctx.lineWidth = 1;
  ctx.strokeRect(x, y, size, size);
}

function drawStrip() {
  const strip = $("strip");
  const ctx = fresh(strip);
  const width = strip.clientWidth / batch.frames.length;
  const gap = width > 4 ? 1 : 0;
  batch.frames.forEach((frame, i) => {
    ctx.fillStyle = frame.confirmed ? "#3a8f63" : "#2a2f34";
    ctx.fillRect(i * width, 3, width - gap, 8);
  });
  ctx.fillStyle = "#fff";
  ctx.fillRect(at * width, 0, Math.max(3, width - gap), 14);
}

function duration(seconds) {
  const minutes = Math.max(1, Math.round(seconds / 60));
  return minutes < 60 ? `${minutes} min` : `${Math.floor(minutes / 60)} h ${minutes % 60} min`;
}

const setText = (id, text) => {
  if ($(id).textContent !== text) $(id).textContent = text;
};

function drawPanel() {
  const frame = current();
  const confirmed = batch.frames.filter((f) => f.confirmed).length;
  if (document.activeElement !== $("number")) $("number").value = at + 1;
  setText("state", frame.confirmed ? "✓ Confirmed" : frame.blind ? "Blind" : "Open");
  $("state").className = frame.confirmed ? "confirmed" : "";
  const left = batch.seconds_left === null ? "" : `, about ${duration(batch.seconds_left)} left`;
  setText("progress", `${confirmed} confirmed${confirmed < batch.frames.length ? left : ""}`);
  const busy = unsaved.size > 0 || sending;
  const trouble = refused || problem;
  setText("saved", trouble ? "Not saved" : busy ? "Saving" : "Saved");
  $("saved").className = trouble || busy ? "" : "ok";
  setText("problem", trouble);
  $("problem").hidden = !trouble;

  const hints = frame.blind ? ["No suggestions here, on purpose. Draw every box."] : frame.hints;
  $("motion").hidden = !frame.offsets;
  if (frame.offsets) {
    $("replay").disabled = !picture;
    $("replay").setAttribute("aria-pressed", String(Boolean(replay)));
    $("replay").firstChild.nodeValue = replay ? "Stop " : "Replay ";
    $("focusBall").disabled = !picture || Boolean(replay);
    $("focusBall").firstChild.nodeValue = whole ? "Find ball " : "Full view ";
    const offset = frame.offsets[replay?.index];
    setText("motionStatus", !replay ? "Slow replay returns to the frame you label."
      : !replay.bitmap ? "Loading original frames…"
      : offset === 0 ? "Target frame · M to stop"
      : `Slow replay · ${offset > 0 ? "+" : ""}${offset} frames · M to stop`);
  }
  if ($("hints").dataset.for !== frame.stem) {
    $("hints").dataset.for = frame.stem;
    $("hints").replaceChildren(...hints.map((hint) => {
      const item = document.createElement("li");
      item.textContent = hint;
      return item;
    }));
  }

  batch.classes.forEach((_, cls) => {
    const button = $("classes").children[cls];
    button.querySelector("b").textContent = frame.boxes.filter((box) => box.cls === cls).length;
    button.className = cls === nextClass && nextClass > 0 ? "next" : "";
  });

  const index = target();
  const box = frame.boxes[index];
  if (!box) {
    setText("box", nextClass ? `The next new box: ${batch.classes[nextClass]}` : "");
  } else {
    const about = suggestion(box);
    const reasons = about?.doubts.length ? `: ${about.doubts.join(", ")}` : "";
    const score = about?.score == null ? "" : frame.filtered && box.cls < 2
      ? `, person detection ${percent(about.score)}` : `, model ${percent(about.score)} sure`;
    setText("box", `${batch.classes[box.cls]}${about ? score + reasons : ", drawn by you"}`);
  }
  drawCloseup(box, index);
}

/** The box that keys act on, large, or else the place under the mouse. */
function drawCloseup(box, index) {
  const element = $("closeup");
  const ctx = fresh(element);
  if (!picture || (!box && !mouse)) return;
  const [w, h] = [element.clientWidth, element.clientHeight];
  if (!box) {
    magnify(ctx, 0, 0, w, h, toPicture(mouse), 2.5, []);
    return;
  }
  const r = rectOf(index);
  const scale = Math.min(6, (0.8 * h) / (r.y2 - r.y1), (0.8 * w) / (r.x2 - r.x1));
  const centre = { x: (r.x1 + r.x2) / 2, y: (r.y1 + r.y2) / 2 };
  magnify(ctx, 0, 0, w, h, centre, scale,
    hidden ? [] : [[r, COLORS[batch.classes[box.cls]]]]);
}

function say(text, ms = 0) {
  clearTimeout(messageTimer);
  $("message").textContent = text;
  $("message").hidden = !text;
  if (ms) messageTimer = setTimeout(() => say(""), ms);
}

// ------------------------------------------------------------------ start

$("strip").addEventListener("click", (event) => {
  open(Math.floor((event.offsetX / $("strip").clientWidth) * batch.frames.length));
});

$("number").addEventListener("change", () => {
  const number = $("number").valueAsNumber;
  $("number").blur();
  if (number) open(Math.round(number) - 1);
});

async function start() {
  batch = await apiGet("batch");
  for (const frame of batch.frames) Object.assign(frame, { undo: [], redo: [] });
  document.title = `Review ${batch.name}`;
  $("total").textContent = batch.frames.length;
  $("number").max = batch.frames.length;
  batch.classes.forEach((name, cls) => {
    const button = document.createElement("button");
    const key = document.createElement("kbd");
    key.textContent = cls + 1;
    const color = document.createElement("i");
    color.style.background = COLORS[name];
    button.append(key, color, name, document.createElement("b"));
    // Without the focus, so that Space still confirms the frame.
    button.addEventListener("pointerdown", (event) => event.preventDefault());
    button.addEventListener("mousedown", (event) => event.preventDefault());
    button.addEventListener("click", () => {
      setClass(cls);
      render();
    });
    $("classes").append(button);
  });
  new ResizeObserver(render).observe($("stage"));
  const first = batch.frames.findIndex((frame) => !frame.confirmed);
  const requested = new URLSearchParams(location.search).get("frame");
  const linked = batch.frames.findIndex((frame) => frame.stem === requested);
  await open(linked >= 0 ? linked : Math.max(0, first));
  if (first < 0) say("All frames are confirmed. The labels are in the batch's folder, in corrected/.");
}

start().catch((error) => {
  $("problem").textContent = error.message;
  $("problem").hidden = false;
});
