// The page for correcting tracks. Loaded after common.js.
//
// The server holds the truth: every change is sent to it, and the answer says who is different
// now. `at` is always the frame whose picture is on the screen, never one that is still loading,
// so a box is never written to another frame than the one the person sees.
"use strict";

const [NONE, FILLED, KEY, HAND] = [0, 1, 2, 3]; // as in tracks.py
const IDLE_MS = 60_000; // a longer pause doesn't count as work
const LOOK_MS = 250; // nothing can be confirmed before it was on screen this long
const TIME_EVERY_MS = 15_000;
const RETRY_MS = 2000;
const AHEAD = 10; // decoded pictures take 8 MB each
const BEHIND = 3;
const CLICK_PX = 4; // a smaller move of the mouse is a click
const MIN_BOX = 6; // picture pixels
const EDGE_REACH = 11; // how near an edge the mouse takes hold of it, in screen pixels
const MAX_ZOOM = 16;
const SPEEDS = [0.25, 0.5, 1, 1.5, 2];
const REACHES = [0, 3, 5, 10, 15, 30];
const AROUND_MOMENT_S = 0.7;
const FILL_MARGIN = 3; // frames before and after an overlap, where the boxes are good again
const NAMES_PX = 96; // left of the rows
const ROW_PX = 13;
const DETAIL_FRAMES = 60; // before and after this one
const KIND_COLORS = ["", "#5a6570", "#4cc9f0", "#ffd23f"];

const $ = (id) => document.getElementById(id);
const canvas = $("picture");
const clamp = (value, low, high) => Math.min(high, Math.max(low, value));

let clip = null;
let people = new Map(); // id: {role, name, kinds, boxes, first, last}
let moments = [];
let confirmed = new Set();
let estimate = { spent_s: 0, left_s: null };
let revision = 0;
let loaded = 0; // pictures the server has ready

let at = -1; // the frame on screen
let picture = null;
let wanted = -1; // the frame asked for last
let shownAt = 0;
let arrivedAt = 0; // when the open moment's picture came on the screen, Infinity until then
let playing = null; // {frame, time, until}
let speed = 1;
let reach = 10;
let selected = null; // ids
let hot = null;
let moment = null;
let mark = null; // {key: "f" or "v", id, frame}: the first of two frames
let picking = null; // {key: "j" or "c", id, suggestion}
let view = { scale: 1, x: 0, y: 0 }; // screen = x + picture * scale
let whole = true;
let following = false;
let mouse = null;
let drag = null;
let hidden = false;
let messageTimer = 0;

const boxAt = (id, frame, all = people) => {
  const person = all.get(id);
  if (!person?.kinds[frame]) return null;
  const [x, y, w, h] = person.boxes.subarray(frame * 4, frame * 4 + 4);
  return { x1: x, y1: y, x2: x + w, y2: y + h };
};
const stretchOf = (frame) => clip.stretches.findIndex(([, last]) => frame <= last);
const clock = (frame) => {
  const tenths = Math.floor((frame / clip.fps) * 10 + 1e-6);
  return `${Math.floor(tenths / 600)}:${((tenths % 600) / 10).toFixed(1).padStart(4, "0")}`;
};
const colorOf = (id) => `hsl(${(id * 137.5) % 360} 85% 65%)`;
const labelOf = (id) => {
  const { role, name } = people.get(id);
  return `${id}${role === "referee" ? " REF" : ""}${name ? ` ${name}` : ""}`;
};

// ------------------------------------------------------------------ the server

// After a split or a change of places, the person on the screen has another number. The selection
// and changes already on their way stay with the person, not with the number.
const renumbered = []; // for each answer a Map of old number: new number
const numberSince = (start, id) =>
  renumbered.slice(start).reduce((now, numbers) => numbers.get(now) ?? now, id);

/** Who has the box now that `id` had, on this frame or on their nearest one. */
function numberNow(id, before) {
  const { first, last } = before.get(id);
  const frame = clamp(at, first, last);
  const old = boxAt(id, frame, before);
  if (!old) return id;
  const hasIt = (who, all) => {
    const box = boxAt(who, frame, all);
    return box !== null && Object.keys(old).every((side) => Math.abs(box[side] - old[side]) < 0.01);
  };
  if (hasIt(id, people)) return id;
  return [...people.keys()].find((who) => hasIt(who, people) && !hasIt(who, before)) ?? id;
}

function take(data, before = people) {
  people = new Map(people);
  for (const [key, value] of Object.entries(data.people)) {
    const id = Number(key);
    if (!value) {
      people.delete(id);
      continue;
    }
    const kinds = Uint8Array.from(value.kinds, Number);
    const boxes = new Float64Array(kinds.length * 4);
    let next = 0;
    kinds.forEach((kind, frame) => {
      if (kind) for (let side = 0; side < 4; side++) boxes[frame * 4 + side] = value.boxes[next++];
    });
    const person = { role: value.role, name: value.name, kinds, boxes };
    person.first = kinds.findIndex(Boolean);
    person.last = kinds.findLastIndex(Boolean);
    people.set(id, person);
  }
  ({ moments, estimate, revision } = data);
  confirmed = new Set(data.confirmed);
  const numbers = new Map([...before.keys()].map((id) => [id, numberNow(id, before)]));
  renumbered.push(numbers);
  const next = numbers.get(selected);
  if (next !== selected) choose(people.has(next) ? next : null);
  else if (!people.has(selected)) choose(null);
  const field = $("name").dataset; // a name that is being typed
  if (field.id) field.id = numbers.get(Number(field.id)) ?? field.id;
  if (moment) moment = moments.find((m) => sameMoment(m, moment)) ?? moment;
  hot = null;
  listChanged = true;
}

async function reload() {
  const data = await apiGet("state");
  const before = people;
  clip = data.clip;
  people = new Map();
  take(data, before);
}

let queue = Promise.resolve();
let sending = 0;
let refusals = 0;
let away = false; // the server doesn't answer
let missed = 0; // changes that weren't accepted because of that
let trouble = "";

/** Sends one change after the other. Resolves to true if it was done. */
function send(path, body = {}) {
  if (away) {
    missed++;
    say("Not changed. The server doesn't answer: go on when it is back.", 5000);
    return Promise.resolve(false);
  }
  sending++;
  const before = refusals;
  const start = renumbered.length;
  const result = queue.then(async () => {
    try {
      // One before this was refused. This one may build on it, so it isn't done either.
      if (before !== refusals) return false;
      const op = { ...body.op };
      for (const key of ["id", "other", "keep", "gone"]) {
        if (key in op) op[key] = numberSince(start, op[key]);
      }
      const data = await post(path, { ...body, ...(body.op && { op }), revision });
      const was = selected;
      take(data);
      if (selected !== was && selected !== null) data.message += `. ${selected} is selected now`;
      if (missed && sending === 1) {
        say(`Back again. Steps not done while it was away: ${missed}. Please repeat them.`);
        missed = 0;
      } else if (data.message) {
        say(data.message, 5000);
      }
      return true;
    } catch (error) {
      await reload().catch(() => {});
      refusals++;
      const rest = sending - 1 + missed;
      missed = 0;
      const text = error.status > 400 ? `Not saved. ${error.message}` : error.message;
      if (rest) say(`${text.replace(/\.$/, "")}. Not done after that: ${rest} more.`);
      else say(text, 8000);
      return false;
    } finally {
      sending--;
      render();
    }
  });
  queue = result.catch(() => {});
  render();
  return result;
}

const change = (op, args) => send("change", { op: { op, ...args } });

/**
 * Asks again until the server answers. It does a change only on the revision that the change was
 * made on, so nothing is done twice.
 */
async function post(path, body) {
  for (;;) {
    let data = null;
    let refused = null;
    try {
      data = await apiPost(path, body);
    } catch (error) {
      refused = error;
    }
    if (!refused || refused.status) {
      if (away) {
        away = false;
        trouble = "";
        poll();
        if (refused) {
          throw new Error("Back again. The connection broke during your last change: "
            + "please check whether it is there.");
        }
      }
      if (refused) throw refused;
      return data;
    }
    away = true;
    trouble = `Not saved yet, trying again. ${refused.message}`;
    render();
    await new Promise((done) => setTimeout(done, RETRY_MS));
  }
}

async function poll() {
  const total = clip.last - clip.first + 1;
  for (;;) {
    const data = await apiGet("progress").catch(() => null);
    if (data) {
      loaded = data.loaded;
      if (data.error) trouble = data.error;
      if (wanted !== at) show(wanted);
      render();
      if (loaded >= total || data.error) return;
    }
    await new Promise((done) => setTimeout(done, 500));
  }
}

addEventListener("beforeunload", (event) => {
  if (sending) event.preventDefault();
});

// ------------------------------------------------------------------ time spent

let lastActive = performance.now();
const spent = new Map(); // stretch: seconds that the server doesn't know about yet

function active() {
  const now = performance.now();
  if (at >= 0 && now - lastActive <= IDLE_MS) {
    const stretch = stretchOf(at);
    spent.set(stretch, (spent.get(stretch) ?? 0) + (now - lastActive) / 1000);
  }
  lastActive = now;
}

async function sendTime() {
  for (const [stretch, seconds] of [...spent]) {
    spent.delete(stretch);
    try {
      ({ estimate } = await apiPost("time", { stretch, seconds: Math.min(120, seconds) }));
    } catch {
      spent.set(stretch, (spent.get(stretch) ?? 0) + seconds);
    }
  }
}

// ------------------------------------------------------------------ pictures and playing

const ready = new Map(); // frame: ImageBitmap
const loading = new Set();

async function fetchPicture(frame) {
  const response = await fetch(`/api/frame?i=${frame}`);
  if (!response.ok) throw new Error(`Frame ${frame} isn't there`);
  return createImageBitmap(await response.blob());
}

async function load(frame) {
  if (ready.has(frame) || loading.has(frame)) return;
  if (frame < clip.first || frame > clip.last || frame >= clip.first + loaded) return;
  loading.add(frame);
  try {
    ready.set(frame, await fetchPicture(frame));
    if (frame === wanted && wanted !== at) put(frame);
  } catch {
    // The server is away for a moment. Only the frame that somebody waits for is asked for again.
    setTimeout(() => frame === wanted && wanted !== at && load(frame), RETRY_MS / 4);
  } finally {
    loading.delete(frame);
  }
}

/** Puts a loaded picture on the screen. */
function put(frame) {
  at = wanted = frame;
  picture = ready.get(frame);
  shownAt = performance.now();
  if (arrivedAt === Infinity) arrivedAt = shownAt;
  for (const [other, bitmap] of ready) {
    if (other < at - BEHIND || other > at + AHEAD) {
      bitmap.close();
      ready.delete(other);
    }
  }
  draw(); // at once, so that the picture and its number never differ, not for one refresh
}

function show(frame) {
  wanted = clamp(frame, clip.first, clip.last);
  if (ready.has(wanted)) put(wanted);
  else load(wanted);
  if (loading.size > AHEAD) return; // an arrow key held down: no preloading for frames gone by
  for (let next = wanted + 1; next <= wanted + AHEAD; next++) load(next);
  load(wanted - 1);
}

function go(frame) {
  playing = null;
  show(frame);
}

function play(from, until) {
  show(from);
  playing = { frame: wanted, time: performance.now(), until: Math.min(until, clip.last) };
  requestAnimationFrame(tick);
}

function tick(now) {
  if (!playing) return;
  active();
  if (at !== wanted) {
    playing.time = now; // the first picture is still on its way
  } else {
    const due = playing.frame + Math.floor(((now - playing.time) / 1000) * clip.fps * speed);
    let next = Math.min(due, playing.until);
    while (next > at && !ready.has(next)) next--;
    if (next > at) put(next);
    if (due - at > 5) playing = { ...playing, frame: at, time: now }; // late: slower, no leap
    for (let ahead = at + 1; ahead <= at + AHEAD; ahead++) load(ahead);
    if (at >= playing.until) playing = null;
  }
  if (playing) requestAnimationFrame(tick);
  else render();
}

/** Plays to the end of the 5 s, and from there on through the next. */
function togglePlay() {
  if (playing) {
    playing = null;
    return;
  }
  const from = at >= clip.last ? clip.first : at;
  const [, last] = clip.stretches[stretchOf(from === clip.first ? from : from + 1)];
  play(from, last);
}

// ------------------------------------------------------------------ moments

const sameMoment = (a, b) => a.kind === b.kind && `${a.people}` === `${b.people}`
  && Math.abs(a.frame - b.frame) <= clip.fps / 2;

function openMoment(next) {
  moment = next;
  mark = picking = null;
  if (next.people.length && !next.people.includes(selected)) select(next.people[0]);
  arrivedAt = Infinity;
  go(next.frame);
}

function markSeen(which) {
  if (!which || which.seen || !moments.includes(which)) return;
  which.seen = true;
  const { kind, people: ids, frame } = which;
  send("seen", { kind, people: ids, frame, seen: true });
}

function nextMoment() {
  const now = performance.now();
  if (moment && !moment.seen && now - arrivedAt < LOOK_MS) {
    arrivedAt = Math.max(arrivedAt, now); // so that a third quick press doesn't count either
    return;
  }
  const here = moment ? moments.indexOf(moment) : -1;
  markSeen(moment);
  const open = (m) => !m.seen;
  const after = here >= 0 ? moments.slice(here + 1) : moments.filter((m) => m.frame >= at);
  const next = after.find(open) ?? moments.find(open);
  if (next) openMoment(next);
  else {
    moment = null;
    say("No moments left. Play each stretch once, then confirm it with Enter.");
  }
}

function previousMoment() {
  const here = moment ? moments.indexOf(moment) : moments.findIndex((m) => m.frame >= at);
  const before = moments[(here < 0 ? moments.length : here) - 1];
  if (before) openMoment(before);
}

function playMoment() {
  const [first, last] = moment ? [moment.first, moment.last] : [at, at];
  const around = Math.round(AROUND_MOMENT_S * clip.fps);
  const long = moment?.kind === "count" ? first + around : last;
  play(first - around, long + around);
}

let confirming = false;

async function confirmStretch() {
  const now = performance.now();
  const seen = at === wanted && now - shownAt >= LOOK_MS;
  if (!seen || picking) shownAt = now; // so that the next quick press doesn't count either
  if (picking?.key === "j") return join();
  if (!seen || confirming) return;
  const stretch = stretchOf(at);
  const inside = (m) => stretchOf(m.frame) === stretch;
  if (moment && inside(moment)) markSeen(moment);
  const open = moments.find((m) => inside(m) && !m.seen);
  if (open) {
    const left = moments.filter((m) => inside(m) && !m.seen).length;
    openMoment(open);
    say(`${left} moment${left > 1 ? "s" : ""} still to look at in these 5 s. N goes on.`, 6000);
    return;
  }
  if (!confirmed.has(stretch)) {
    confirming = true;
    try {
      await sendTime();
      if (!(await change("confirm", { stretch }))) return;
    } finally {
      confirming = false;
    }
  }
  moment = null;
  const count = clip.stretches.length;
  const later = clip.stretches.map((_, k) => (stretch + 1 + k) % count);
  const next = later.find((k) => !confirmed.has(k));
  if (next === undefined) {
    say("Everything is confirmed. The tracks are in the seed's folder, in corrected/.");
  } else {
    go(clip.stretches[next][0]);
  }
}

function reopenStretch() {
  if (confirmed.has(stretchOf(at))) change("reopen", { stretch: stretchOf(at) });
}

// ------------------------------------------------------------------ editing

/** Everything that sets `selected` goes through here: J and C belong to the person they began with. */
function choose(id) {
  selected = id;
  if (picking && picking.id !== id) {
    picking = null;
    say("");
  }
}

function select(id) {
  choose(id);
  if (id === null) return;
  const row = order().indexOf(id) * ROW_PX;
  const box = $("scroll");
  if (row < box.scrollTop || row + ROW_PX > box.scrollTop + box.clientHeight) {
    box.scrollTop = row - box.clientHeight / 2;
  }
}

/** On this frame, but panned out of view: nobody would see what happened to the box. */
function outOfView(id) {
  const box = boxAt(id, at);
  if (!box) return false;
  const r = toScreen(box);
  return r.x2 <= 0 || r.y2 <= 0 || r.x1 >= canvas.clientWidth || r.y1 >= canvas.clientHeight;
}

const sayOutOfView = () => say(`${selected} is out of view. 0 shows the whole picture.`, 4000);

/** Needs a selected person, in view unless `anywhere`: says so if there is none. */
function withPerson(act, anywhere = false) {
  return (event) => {
    if (selected === null) say("Select a person first: click their box, or press Tab.", 4000);
    else if (!anywhere && outOfView(selected)) sayOutOfView();
    else act(event);
  };
}

function setBox(id, r) {
  change("box", { id, frame: at, box: [r.x1, r.y1, r.x2 - r.x1, r.y2 - r.y1], reach });
}

async function addPerson(r) {
  const before = new Set(people.keys());
  const box = [r.x1, r.y1, r.x2 - r.x1, r.y2 - r.y1];
  if (!(await change("add", { frame: at, box, role: "player" }))) return;
  select([...people.keys()].find((id) => !before.has(id)));
  render();
}

/** F and V: the first press marks a frame, the second does it from there to here. */
function fromTo(key, op, what) {
  if (mark?.key !== key || mark.id !== selected) {
    if (key === "f" && !boxAt(selected, at)) {
      say(`${selected} has no box here. Draw one first.`, 4000);
      return;
    }
    mark = { key, id: selected, frame: at };
    say(`${what} from here. Go to the last frame, then ${key.toUpperCase()} again. Esc cancels.`);
    return;
  }
  const [first, last] = [Math.min(mark.frame, at), Math.max(mark.frame, at)];
  mark = null;
  change(op, { id: selected, first, last });
}

/** The moment's stretch for the selected person, a little longer, as far as they are visible. */
function fillMoment() {
  if (!moment || moment.last <= moment.first || !moment.people.includes(selected)) {
    say("G fills in an overlap or a jump: go to one with N first. Otherwise use F … F.", 5000);
    return;
  }
  const { kinds } = people.get(selected);
  let [first, last] = [moment.first, moment.last];
  for (let k = 0; k < FILL_MARGIN; k++) {
    if (kinds[first - 1]) first--;
    if (kinds[last + 1]) last++;
  }
  change("fill", { id: selected, first, last });
}

function pick(key) {
  if (picking?.key === key) {
    if (key === "j") join();
    return;
  }
  const near = moments
    .filter((m) => m.join !== null && m.people[0] === selected)
    .sort((a, b) => Math.abs(a.frame - at) - Math.abs(b.frame - at))[0];
  picking = { key, id: selected, suggestion: key === "j" ? near?.join ?? null : null };
  if (key === "c") say(`${selected} changes places from here on with … Click them. Esc cancels.`);
  else if (picking.suggestion === null) say(`Join ${selected} with … Click them. Esc cancels.`);
  else say(`Join ${selected} with ${picking.suggestion}? J again, or click somebody else.`);
}

function picked(other) {
  const { key } = picking;
  picking = null;
  say("");
  if (key === "c") {
    change("swap", { id: selected, other, frame: at });
    return;
  }
  // The one who comes first keeps the number.
  const [keep, gone] = people.get(other).first < people.get(selected).first
    ? [other, selected] : [selected, other];
  change("merge", { keep, gone }).then((done) => {
    if (done && selected === null) select(keep); // where they are joined, nobody has a box here
    render();
  });
}

function join() {
  if (picking.suggestion !== null) picked(picking.suggestion);
}

const sayNotHere = (id) => say(`${id} isn't in this frame. Home goes to them.`, 5000);

function remove() {
  if (boxAt(selected, at)) change("delete", { id: selected });
  else sayNotHere(selected);
}

function rename() {
  $("name").focus();
  $("name").select();
}

function selectNext(direction) {
  const middle = (id) => boxAt(id, at).x1;
  const first = (id) => (moment?.frame === at && moment.people.includes(id) ? 0 : 1);
  const visible = [...people.keys()].filter((id) => boxAt(id, at))
    .sort((a, b) => first(a) - first(b) || middle(a) - middle(b));
  if (!visible.length) return;
  const place = visible.indexOf(selected);
  const next = place < 0 ? (direction > 0 ? 0 : visible.length - 1) : place + direction;
  select(visible[(next + visible.length) % visible.length]);
  const r = toScreen(boxAt(selected, at));
  const centre = { x: (r.x1 + r.x2) / 2, y: (r.y1 + r.y2) / 2 };
  if (!contains({ x1: 0, y1: 0, x2: canvas.clientWidth, y2: canvas.clientHeight }, centre)) {
    view.x += canvas.clientWidth / 2 - centre.x;
    view.y += canvas.clientHeight / 2 - centre.y;
    keepInView();
  }
}

function step(event, by) {
  go((wanted < 0 ? at : wanted) + by * (event.shiftKey ? 10 : 1));
}

const oneOf = (list, value, by) => list[clamp(list.indexOf(value) + by, 0, list.length - 1)];

function setSpeed(by) {
  speed = oneOf(SPEEDS, speed, by);
  if (playing) playing = { ...playing, frame: at, time: performance.now() };
}

function cancel() {
  if (picking || mark) {
    picking = mark = null;
    say("");
  } else {
    choose(null);
  }
}

const KEYS = {
  " ": togglePlay,
  Enter: (event) => (event.shiftKey ? reopenStretch() : confirmStretch()),
  n: (event) => (event.shiftKey ? previousMoment() : nextMoment()),
  m: playMoment,
  ArrowLeft: (event) => step(event, -1),
  ArrowRight: (event) => step(event, 1),
  Home: withPerson(() => go(people.get(selected).first), true),
  End: withPerson(() => go(people.get(selected).last), true),
  ",": () => setSpeed(-1),
  ".": () => setSpeed(1),
  Tab: (event) => selectNext(event.shiftKey ? -1 : 1),
  j: withPerson(() => pick("j")),
  c: withPerson(() => pick("c")),
  s: withPerson(() => change("split", { id: selected, frame: at })),
  f: withPerson(() => fromTo("f", "fill", "Fill in")),
  v: withPerson(() => fromTo("v", "hide", "Not visible")),
  g: withPerson(fillMoment),
  "[": () => (reach = oneOf(REACHES, reach, -1)),
  "]": () => (reach = oneOf(REACHES, reach, 1)),
  1: withPerson(() => change("role", { id: selected, role: "player" })),
  2: withPerson(() => change("role", { id: selected, role: "referee" })),
  t: withPerson(rename),
  x: withPerson(remove),
  h: () => (hidden = true),
  z: () => zoomHere(),
  0: () => {
    whole = true;
    following = false;
  },
  Escape: cancel,
};
Object.assign(KEYS, { p: KEYS[1], r: KEYS[2], Delete: KEYS.x });
const COMMANDS = {
  z: (event) => send(event.shiftKey ? "redo" : "undo"),
  y: () => send("redo"),
};
const REPEATING = new Set(["ArrowLeft", "ArrowRight", "Tab"]);
const WHILE_PLAYING = new Set([" ", ",", ".", "h", "z", "0", "Tab", "[", "]"]);

addEventListener("keydown", (event) => {
  if (at < 0 || isTyping(event) || event.altKey) return;
  const key = keyName(event);
  const act = (event.ctrlKey || event.metaKey ? COMMANDS : KEYS)[key];
  if (!act) return;
  event.preventDefault();
  active();
  if (event.repeat && !REPEATING.has(key)) return;
  if (drag) {
    if (key === "Escape") drag = null;
  } else {
    if (!WHILE_PLAYING.has(key)) playing = null;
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

// ------------------------------------------------------------------ zoom

const wholeScale = () => Math.min(
  canvas.clientWidth / clip.width, canvas.clientHeight / clip.height,
);

const toScreen = (r) => ({
  x1: view.x + r.x1 * view.scale,
  y1: view.y + r.y1 * view.scale,
  x2: view.x + r.x2 * view.scale,
  y2: view.y + r.y2 * view.scale,
});

const toPicture = (p) => ({
  x: clamp((p.x - view.x) / view.scale, 0, clip.width),
  y: clamp((p.y - view.y) / view.scale, 0, clip.height),
});

function keepInView() {
  const place = (offset, size, room) =>
    size <= room ? (room - size) / 2 : clamp(offset, room - size, 0);
  view.x = place(view.x, clip.width * view.scale, canvas.clientWidth);
  view.y = place(view.y, clip.height * view.scale, canvas.clientHeight);
}

function zoom(factor, point) {
  const scale = clamp(view.scale * factor, wholeScale(), MAX_ZOOM);
  view.x = point.x - ((point.x - view.x) * scale) / view.scale;
  view.y = point.y - ((point.y - view.y) * scale) / view.scale;
  view.scale = scale;
  whole = scale <= wholeScale() * 1.001;
  keepInView();
}

/** Zooms to the selected person and stays with them, or to the mouse. */
function zoomHere() {
  if (!whole) {
    whole = true;
    following = false;
    return;
  }
  const box = boxAt(selected, at);
  if (box) {
    const r = toScreen(box);
    zoom(clamp(canvas.clientHeight / 3 / (r.y2 - r.y1), 1.5, 8), { x: r.x1, y: r.y1 });
    following = true;
  } else {
    zoom(3, mouse ?? { x: canvas.clientWidth / 2, y: canvas.clientHeight / 2 });
  }
}

/** The person's place averaged over a third of a second, so that the view doesn't shake. */
function follow() {
  let [x, y, count] = [0, 0, 0];
  for (let frame = at - 5; frame <= at + 5; frame++) {
    const box = boxAt(selected, frame);
    if (!box) continue;
    x += (box.x1 + box.x2) / 2;
    y += (box.y1 + box.y2) / 2;
    count++;
  }
  if (!count) return;
  view.x = canvas.clientWidth / 2 - (x / count) * view.scale;
  view.y = canvas.clientHeight / 2 - (y / count) * view.scale;
}

// ------------------------------------------------------------------ mouse

const area = (r) => (r.x2 - r.x1) * (r.y2 - r.y1);
const contains = (r, p, margin = 0) =>
  p.x > r.x1 - margin && p.x < r.x2 + margin && p.y > r.y1 - margin && p.y < r.y2 + margin;

/** People under a point, the smallest box first. */
function under(p) {
  const rects = new Map();
  for (const id of people.keys()) {
    const box = boxAt(id, at);
    if (box && contains(toScreen(box), p)) rects.set(id, box);
  }
  return [...rects.keys()].sort((a, b) => area(rects.get(a)) - area(rects.get(b)));
}

/** What a press would take hold of, on the selected person's box only: {edges}, {middle}, null. */
function grab(p) {
  const box = boxAt(selected, at);
  if (!box) return null;
  const r = toScreen(box);
  if (!contains(r, p, EDGE_REACH)) return null;
  const [w, h] = [r.x2 - r.x1, r.y2 - r.y1];
  const middle = Math.hypot(p.x - (r.x1 + r.x2) / 2, p.y - (r.y1 + r.y2) / 2);
  if (middle < Math.min(9, w / 3, h / 3)) return { middle: true };
  // Inside a small box, less than a quarter of it belongs to each edge.
  const [inX, inY] = [Math.min(EDGE_REACH, w / 4), Math.min(EDGE_REACH, h / 4)];
  const edges = {};
  if (p.x < r.x1 + inX) edges.x1 = true;
  else if (p.x > r.x2 - inX) edges.x2 = true;
  if (p.y < r.y1 + inY) edges.y1 = true;
  else if (p.y > r.y2 - inY) edges.y2 = true;
  return Object.keys(edges).length ? { edges } : null;
}

function cursor(grabbed) {
  if (picking) return "pointer";
  if (!grabbed) return "crosshair";
  if (grabbed.middle) return "move";
  const { x1, y1, x2, y2 } = grabbed.edges;
  if ((x1 && y1) || (x2 && y2)) return "nwse-resize";
  if ((x1 && y2) || (x2 && y1)) return "nesw-resize";
  return x1 || x2 ? "ew-resize" : "ns-resize";
}

function moved(r, dx, dy) {
  dx = clamp(dx, -r.x1, clip.width - r.x2);
  dy = clamp(dy, -r.y1, clip.height - r.y2);
  return { x1: r.x1 + dx, y1: r.y1 + dy, x2: r.x2 + dx, y2: r.y2 + dy };
}

function resized(r, edges, dx, dy) {
  const out = { ...r };
  if (edges.x1) out.x1 = clamp(r.x1 + dx, 0, r.x2 - MIN_BOX);
  if (edges.x2) out.x2 = clamp(r.x2 + dx, r.x1 + MIN_BOX, clip.width);
  if (edges.y1) out.y1 = clamp(r.y1 + dy, 0, r.y2 - MIN_BOX);
  if (edges.y2) out.y2 = clamp(r.y2 + dy, r.y1 + MIN_BOX, clip.height);
  return out;
}

const place = (event) => {
  const r = canvas.getBoundingClientRect();
  return { x: event.clientX - r.x, y: event.clientY - r.y };
};

canvas.addEventListener("pointerdown", (event) => {
  event.preventDefault();
  document.activeElement?.blur();
  if (!picture || drag) return;
  active();
  playing = null;
  wanted = at; // stay on the picture that the mouse is on
  mouse = place(event);
  if (event.button !== 0) {
    drag = { kind: "pan", start: mouse, view: { ...view } };
  } else {
    const grabbed = event.shiftKey || hidden || picking ? null : grab(mouse);
    const kind = !grabbed ? "draw" : grabbed.middle ? "move" : "resize";
    const isNew = event.shiftKey || selected === null;
    drag = { kind, start: mouse, ...grabbed, from: grabbed && boxAt(selected, at),
      corner: toPicture(mouse), rect: null, isNew };
  }
  canvas.setPointerCapture(event.pointerId);
  render();
});

canvas.addEventListener("pointermove", (event) => {
  if (!picture) return;
  active();
  mouse = place(event);
  if (drag) pull();
  else hover(event.shiftKey);
  render();
});

function hover(shift) {
  hot = under(mouse)[0] ?? null;
  canvas.style.cursor = cursor(shift || hidden ? null : grab(mouse));
}

function pull() {
  const [dx, dy] = [mouse.x - drag.start.x, mouse.y - drag.start.y];
  // An edge or the middle dot follows at once: a pixel or two is a usual correction.
  const free = drag.kind === "draw" || drag.kind === "pan";
  if (free && !drag.started && Math.hypot(dx, dy) < CLICK_PX) return;
  drag.started = true;
  if (drag.kind === "pan") {
    following = false;
    view.x = drag.view.x + dx;
    view.y = drag.view.y + dy;
    keepInView();
  } else if (drag.kind === "draw") {
    if (picking) return;
    const [p, { corner }] = [toPicture(mouse), drag];
    drag.rect = { x1: Math.min(p.x, corner.x), y1: Math.min(p.y, corner.y),
      x2: Math.max(p.x, corner.x), y2: Math.max(p.y, corner.y) };
  } else {
    const [px, py] = [dx / view.scale, dy / view.scale];
    drag.rect = drag.kind === "move" ? moved(drag.from, px, py)
      : resized(drag.from, drag.edges, px, py);
  }
}

canvas.addEventListener("pointerup", (event) => {
  if (!drag) return;
  active();
  const { kind, rect, start, from, isNew } = drag;
  drag = null;
  if (kind === "pan") {
    hover(event.shiftKey);
    return render();
  }
  const stayed = kind !== "draw" && mouse.x === start.x && mouse.y === start.y;
  if (!rect || stayed) {
    // A click. Another click on the same spot reaches the person underneath.
    const ids = under(start);
    if (picking) {
      const other = ids.find((id) => id !== selected);
      if (other !== undefined) picked(other);
    } else {
      if (ids.length) select(ids[(ids.indexOf(selected) + 1) % ids.length]);
      else if (!from) select(null);
    }
  } else if (rect.x2 - rect.x1 >= MIN_BOX && rect.y2 - rect.y1 >= MIN_BOX) {
    if (isNew && kind === "draw") addPerson(rect);
    else if (outOfView(selected)) sayOutOfView();
    else setBox(selected, rect);
  }
  hover(event.shiftKey);
  render();
});

canvas.addEventListener("pointercancel", () => {
  drag = null;
  render();
});

canvas.addEventListener("pointerleave", () => {
  if (drag) return;
  mouse = hot = null;
  render();
});

canvas.addEventListener("contextmenu", (event) => event.preventDefault());

canvas.addEventListener("wheel", (event) => {
  event.preventDefault();
  if (!picture || drag) return;
  active();
  following = false;
  mouse = place(event);
  const pixels = event.deltaY * (event.deltaMode === 1 ? 33 : 1);
  zoom(Math.exp(-pixels * (event.ctrlKey ? 0.01 : 0.002)), mouse);
  hover(event.shiftKey);
  render();
}, { passive: false });

// ------------------------------------------------------------------ drawing

let waiting = false;
function render() {
  if (waiting || !clip) return;
  waiting = true;
  requestAnimationFrame(() => {
    waiting = false;
    draw();
  });
}

function draw() {
  if (whole) view.scale = wholeScale();
  if (following && !drag) follow();
  keepInView();
  drawPicture();
  drawHead();
  drawRows();
  drawDetail();
  drawPanel();
}

/** The canvas ready to be drawn on in screen pixels, cleared. */
function fresh(element, height = element.clientHeight) {
  const ratio = devicePixelRatio;
  const [w, h] = [Math.round(element.clientWidth * ratio), Math.round(height * ratio)];
  if (element.width !== w || element.height !== h) Object.assign(element, { width: w, height: h });
  const ctx = element.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, element.clientWidth, height);
  return ctx;
}

function drawPicture() {
  const ctx = fresh(canvas);
  if (!picture) return;
  ctx.imageSmoothingEnabled = view.scale < 3;
  ctx.drawImage(picture, view.x, view.y, clip.width * view.scale, clip.height * view.scale);
  if (hidden) return;
  for (const id of people.keys()) if (id !== selected) drawBox(ctx, id, boxAt(id, at));
  const own = drag?.rect && !drag.isNew ? drag.rect : boxAt(selected, at);
  if (selected !== null) drawBox(ctx, selected, own);
  if (drag?.rect && drag.isNew) outline(ctx, toScreen(drag.rect), "#fff", 2);
  if (picking?.suggestion != null) drawGhost(ctx, picking.suggestion);
  else if (moment?.join != null && moment.frame === at) drawGhost(ctx, moment.join);
}

function outline(ctx, r, color, width, dash = []) {
  const box = [r.x1, r.y1, r.x2 - r.x1, r.y2 - r.y1];
  ctx.setLineDash([]);
  ctx.strokeStyle = "rgb(0 0 0 / 55%)";
  ctx.lineWidth = width + 2;
  ctx.strokeRect(...box);
  ctx.setLineDash(dash);
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.strokeRect(...box);
  ctx.setLineDash([]);
}

function tag(ctx, r, text, color) {
  ctx.font = "600 11px system-ui, sans-serif";
  const y = r.y1 >= 16 ? r.y1 - 16 : r.y2 + 2;
  ctx.fillStyle = "rgb(16 18 20 / 80%)";
  ctx.fillRect(r.x1 - 1, y, ctx.measureText(text).width + 6, 14);
  ctx.fillStyle = color;
  ctx.fillText(text, r.x1 + 2, y + 11);
}

function drawBox(ctx, id, box) {
  if (!box) return;
  const r = toScreen(box);
  const focused = id === selected || (picking && id === hot);
  const kind = people.get(id).kinds[at];
  outline(ctx, r, colorOf(id), focused ? 2.5 : 1.5, kind === FILLED && !drag ? [5, 4] : []);
  tag(ctx, r, `${labelOf(id)}${kind === HAND ? " ●" : ""}`, colorOf(id));
  if (id !== selected || drag || playing) return;
  ctx.fillStyle = "#fff";
  const [mx, my] = [(r.x1 + r.x2) / 2, (r.y1 + r.y2) / 2];
  for (const x of [r.x1, mx, r.x2]) {
    for (const y of [r.y1, my, r.y2]) {
      if (x !== mx || y !== my) ctx.fillRect(x - 2.5, y - 2.5, 5, 5);
    }
  }
  ctx.beginPath();
  ctx.arc(mx, my, Math.min(4, (r.x2 - r.x1) / 4), 0, 2 * Math.PI);
  ctx.fill();
}

/** The frame in which the other piece is nearest in time to this one. */
function nearestFrame(id) {
  const { first, last } = people.get(id);
  return clamp(at, first, last);
}

/** Where the other piece starts or ends, if it isn't on this frame itself. */
function drawGhost(ctx, id) {
  if (!people.has(id) || boxAt(id, at)) return;
  const frame = nearestFrame(id);
  const r = toScreen(boxAt(id, frame));
  const seconds = (Math.abs(frame - at) / clip.fps).toFixed(1);
  outline(ctx, r, "#f0b429", 1.5, [3, 5]);
  tag(ctx, r, `${id} ${frame > at ? `in ${seconds} s` : `${seconds} s ago`}`, "#f0b429");
}

const toX = (element, frame) => NAMES_PX
  + ((frame - clip.first) / (clip.last - clip.first + 1)) * (element.clientWidth - NAMES_PX - 4);

function drawPlayhead(ctx, element, height) {
  ctx.fillStyle = "#fff";
  ctx.fillRect(toX(element, at + 0.5) - 1, 0, 2, height);
}

function drawHead() {
  const head = $("head");
  const ctx = fresh(head);
  clip.stretches.forEach(([first, last], k) => {
    const [x1, x2] = [toX(head, first), toX(head, last + 1)];
    ctx.fillStyle = confirmed.has(k) ? "#3a8f63" : k === stretchOf(at) ? "#4a525a" : "#2a2f34";
    ctx.fillRect(x1, 2, x2 - x1 - 1, 9);
  });
  for (const m of moments) {
    ctx.fillStyle = m === moment ? "#fff" : m.seen ? "#4a525a" : "#f0b429";
    ctx.fillRect(toX(head, m.frame) - 1, 14, m === moment ? 3 : 2, 10);
  }
  ctx.fillStyle = "#98a1aa";
  ctx.font = "11px system-ui, sans-serif";
  ctx.fillText("5 s stretches", 6, 10);
  ctx.fillText("moments", 6, 23);
  drawPlayhead(ctx, head, 26);
}

const order = () => [...people.keys()]
  .sort((a, b) => people.get(a).first - people.get(b).first || a - b);

/** The person's frames as runs of the same kind: [kind, first, last]. */
function runsOf(person) {
  if (!person.runs) {
    person.runs = [];
    person.kinds.forEach((kind, frame) => {
      const last = person.runs.at(-1);
      if (last?.[0] === kind) last[2] = frame;
      else person.runs.push([kind, frame, frame]);
    });
  }
  return person.runs;
}

function drawRows() {
  const rows = $("rows");
  const ids = order();
  const height = ids.length * ROW_PX;
  if (rows.style.height !== `${height}px`) rows.style.height = `${height}px`;
  const ctx = fresh(rows, height);
  ctx.font = "11px system-ui, sans-serif";
  ids.forEach((id, row) => {
    const y = row * ROW_PX;
    if (id === selected) {
      ctx.fillStyle = "#343b42";
      ctx.fillRect(0, y, rows.clientWidth, ROW_PX);
    }
    ctx.fillStyle = colorOf(id);
    ctx.fillText(labelOf(id).slice(0, 15), 6, y + 10);
    for (const [kind, first, last] of runsOf(people.get(id))) {
      if (!kind) continue;
      const [x1, x2] = [toX(rows, first), toX(rows, last + 1)];
      ctx.globalAlpha = kind === FILLED ? 0.45 : 1;
      ctx.fillRect(x1, y + 3, Math.max(1, x2 - x1), ROW_PX - 6);
      ctx.globalAlpha = 1;
    }
  });
  drawPlayhead(ctx, rows, height);
}

/** One cell for each frame around this one: tracker, by hand, filled in, not visible. */
function drawDetail() {
  const detail = $("detail");
  const ctx = fresh(detail);
  ctx.font = "11px system-ui, sans-serif";
  ctx.fillStyle = "#98a1aa";
  if (selected === null) {
    ctx.fillText("Nobody selected", 6, 21);
    return;
  }
  ctx.fillText(`${labelOf(selected).slice(0, 8)}, pulls ${reach}`, 6, 21);
  const { kinds } = people.get(selected);
  const cell = (detail.clientWidth - NAMES_PX - 4) / (2 * DETAIL_FRAMES + 1);
  const x = (frame) => NAMES_PX + (frame - at + DETAIL_FRAMES) * cell;
  const [low, high] = [at - DETAIL_FRAMES, at + DETAIL_FRAMES];
  if (mark?.id === selected) {
    const [first, last] = [Math.min(mark.frame, at), Math.max(mark.frame, at)];
    ctx.fillStyle = "#5c4a17";
    ctx.fillRect(x(Math.max(first, low)), 0, (last - Math.max(first, low) + 1) * cell, 34);
  }
  for (let frame = Math.max(low, clip.first); frame <= Math.min(high, clip.last); frame++) {
    if (!kinds[frame]) continue;
    ctx.fillStyle = KIND_COLORS[kinds[frame]];
    const tall = kinds[frame] === HAND ? 20 : 12;
    ctx.fillRect(x(frame), 17 - tall / 2, cell - 1, tall);
  }
  // How far a box that is set here pulls the others along.
  let [first, last] = [at, at];
  const goesOn = (frame) => kinds[frame] && kinds[frame] !== HAND;
  while (kinds[at] && at - first < reach && goesOn(first - 1)) first--;
  while (kinds[at] && last - at < reach && goesOn(last + 1)) last++;
  ctx.fillStyle = "#fff";
  ctx.fillRect(x(first), 30, (last - first + 1) * cell - 1, 2);
  ctx.fillRect(x(at), 2, cell - 1, 3);
}

function duration(seconds) {
  const minutes = Math.max(1, Math.round(seconds / 60));
  return minutes < 60 ? `${minutes} min` : `${Math.floor(minutes / 60)} h ${minutes % 60} min`;
}

const setText = (id, text) => {
  if ($(id).textContent !== text) $(id).textContent = text;
};

let listChanged = true;
function drawPanel() {
  if (document.activeElement !== $("number")) $("number").value = at;
  setText("time", `${clock(Math.max(at, 0))}  ×${speed}`);
  const isConfirmed = confirmed.has(stretchOf(at));
  setText("state", isConfirmed ? "✓ Confirmed" : "Open");
  $("state").className = isConfirmed ? "confirmed" : "";
  const total = clip.last - clip.first + 1;
  const left = estimate.left_s ? `, about ${duration(estimate.left_s)} left` : "";
  setText("progress", loaded < total && !trouble
    ? `Loading pictures: ${Math.floor((100 * loaded) / total)}%`
    : `${confirmed.size} of ${clip.stretches.length}, ${duration(estimate.spent_s)}${left}`);
  setText("saved", trouble ? "Not saved" : sending ? "Saving" : "Saved");
  $("saved").className = trouble || sending ? "" : "ok";
  setText("problem", trouble);
  $("problem").hidden = !trouble;

  const here = [...people.values()].filter((person) => person.kinds[at]);
  const players = here.filter((person) => person.role === "player").length;
  setText("counts", `${players} players, ${here.length - players} referees here, `
    + `${people.size} in the clip`);

  const person = people.get(selected);
  setText("person", person ? labelOf(selected) : "Nobody selected");
  $("name").hidden = !person;
  if (person && document.activeElement !== $("name")) $("name").value = person.name;
  setText("about", aboutPerson());
  drawCloseup();
  drawMoments();
}

function aboutPerson() {
  const person = people.get(selected);
  if (!person) return "Click a box, or press Tab.";
  const what = ["not visible", "filled in", "from the tracker", "set by hand"][person.kinds[at]];
  const other = comparedWith();
  const from = `${clock(person.first)} to ${clock(person.last)}. Here: ${what}.`;
  return other === null ? from : `${from} Right: ${other}. The same person? J J joins them.`;
}

function comparedWith() {
  const other = picking ? picking.suggestion
    : moment?.frame === at && moment.people[0] === selected ? moment.join : null;
  return people.has(other) ? other : null;
}

let compared = { key: "", bitmap: null };

/** The selected person, large. Beside them the one they may be the same as. */
function drawCloseup() {
  const element = $("closeup");
  const ctx = fresh(element);
  const other = comparedWith();
  const [w, h] = [element.clientWidth, element.clientHeight];
  const half = other === null ? w : w / 2 - 2;
  const box = drag?.rect ?? boxAt(selected, at);
  if (box && picture) magnify(ctx, 0, half, h, box, picture, "#fff");
  if (other === null) return;
  const frame = nearestFrame(other);
  const key = `${other} ${frame}`;
  if (compared.key !== key) {
    compared.bitmap?.close();
    compared = { key, bitmap: null };
    fetchPicture(frame).then((bitmap) => {
      if (compared.key === key) compared.bitmap = bitmap;
      render();
    }).catch(() => {});
  } else if (compared.bitmap) {
    magnify(ctx, w / 2 + 2, half, h, boxAt(other, frame), compared.bitmap, "#f0b429");
  }
}

function magnify(ctx, x, w, h, r, bitmap, color) {
  const scale = Math.min(6, (0.8 * h) / (r.y2 - r.y1), (0.8 * w) / (r.x2 - r.x1));
  ctx.save();
  ctx.beginPath();
  ctx.rect(x, 0, w, h);
  ctx.clip();
  ctx.translate(x + w / 2 - ((r.x1 + r.x2) / 2) * scale, h / 2 - ((r.y1 + r.y2) / 2) * scale);
  ctx.drawImage(bitmap, 0, 0, clip.width * scale, clip.height * scale);
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.5;
  ctx.strokeRect(r.x1 * scale, r.y1 * scale, (r.x2 - r.x1) * scale, (r.y2 - r.y1) * scale);
  ctx.restore();
}

function drawMoments() {
  const open = moments.filter((m) => !m.seen).length;
  setText("left", `${open} of ${moments.length} left`);
  const list = $("moments");
  if (listChanged) {
    listChanged = false;
    list.replaceChildren(...moments.map((m) => {
      const item = document.createElement("li");
      const time = document.createElement("span");
      time.textContent = clock(m.frame);
      item.append(time, m.text);
      item.addEventListener("click", () => {
        openMoment(m);
        render();
      });
      return item;
    }));
  }
  moments.forEach((m, k) => {
    const name = `${m.seen ? "seen" : ""} ${m === moment ? "now" : ""}`.trim();
    const item = list.children[k];
    if (item.className === name) return;
    item.className = name;
    if (m === moment) list.scrollTop = item.offsetTop - list.offsetTop - 60;
  });
}

function say(text, ms = 0) {
  clearTimeout(messageTimer);
  $("message").textContent = text;
  $("message").hidden = !text;
  if (ms) messageTimer = setTimeout(() => say(""), ms);
}

// ------------------------------------------------------------------ start

const frameUnder = (element, event) => clip.first + Math.floor(
  ((event.offsetX - NAMES_PX) / (element.clientWidth - NAMES_PX - 4))
    * (clip.last - clip.first + 1),
);

$("head").addEventListener("click", (event) => {
  const frame = frameUnder($("head"), event);
  const gap = (m) => Math.abs(m.frame - frame);
  const near = moments.reduce((best, m) => (best && gap(best) <= gap(m) ? best : m), null);
  if (event.offsetY > 12 && near && gap(near) < clip.fps) openMoment(near);
  else go(frame);
  render();
});

$("rows").addEventListener("click", (event) => {
  const id = order()[Math.floor(event.offsetY / ROW_PX)];
  if (id === undefined) return;
  if (picking) {
    if (id !== selected) picked(id);
  } else {
    select(id);
    if (event.offsetX >= NAMES_PX) go(frameUnder($("rows"), event));
    else if (!boxAt(id, at)) sayNotHere(id); // stay: they may be about to draw the missing box
  }
  render();
});

$("detail").addEventListener("click", (event) => {
  const cell = ($("detail").clientWidth - NAMES_PX - 4) / (2 * DETAIL_FRAMES + 1);
  if (event.offsetX >= NAMES_PX) {
    go(at - DETAIL_FRAMES + Math.floor((event.offsetX - NAMES_PX) / cell));
  }
});

$("number").addEventListener("change", () => {
  const number = $("number").valueAsNumber;
  $("number").blur();
  if (Number.isFinite(number)) go(Math.round(number));
});

$("name").addEventListener("keydown", (event) => {
  if (event.key === "Enter") $("name").blur();
  if (event.key === "Escape") {
    $("name").value = people.get(selected).name;
    $("name").blur();
  }
});

// Whoever was selected when the typing began, also if a click elsewhere ended it.
$("name").addEventListener("focus", () => ($("name").dataset.id = selected));
$("name").addEventListener("blur", () => {
  const id = Number($("name").dataset.id);
  const name = $("name").value.trim();
  if (people.has(id) && people.get(id).name !== name) change("name", { id, name });
});

async function start() {
  await reload();
  document.title = `Review tracks ${clip.group}`;
  Object.assign($("number"), { min: clip.first, max: clip.last });
  new ResizeObserver(render).observe($("stage"));
  setInterval(sendTime, TIME_EVERY_MS);
  const open = clip.stretches.findIndex((_, k) => !confirmed.has(k));
  wanted = clip.stretches[Math.max(0, open)][0];
  poll();
  if (open < 0) say("Everything is confirmed. The tracks are in the seed's folder, in corrected/.");
}

start().catch((error) => {
  $("problem").textContent = error.message;
  $("problem").hidden = false;
});
