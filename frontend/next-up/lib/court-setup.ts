/**
 * What the court setup page works out by itself: which point to ask for next, what is still
 * missing, where a click lands in the source video, and the words for what the server answers.
 */

import type {
  CourtCalibration,
  CourtGap,
  CourtKeyframe,
  CourtLevel,
  CourtProblem,
  CourtRequest,
  Landmarks,
} from "@/lib/api";
import { LEVELS, landmarkLabel, landmarks, type CourtSpec, type Point } from "@/lib/court";
import { formatDuration, formatTime } from "@/lib/format";

/** One picture needs this many to work out the camera, and every further picture a few less. */
export const MIN_POINTS = 6;
export const MIN_POINTS_MORE = 4;
export const MAX_SHOTS = 12;

/** What the coach says a picture shows. It only decides which points are asked for. */
export type Part = "left" | "right" | "both";

/** A picture from the video, and the points marked in it. */
export interface Shot {
  time: number;
  part: Part;
  /** In source-video pixels. */
  points: Landmarks;
  /** The ones the coach can't see. */
  skipped: string[];
}

// --- Which point to ask for ---------------------------------------------------------------

/**
 * The order to ask in: points that are easy to find, and early on the ones that span the court
 * from half court to the baseline, because the length can only be measured across that. The other
 * landmarks are for the coach to choose.
 */
export function askOrder(part: Part): string[] {
  const ends = part === "both" ? ["left", "right"] : [part];
  const atEnds = (...spots: string[]) =>
    spots.flatMap((spot) => ends.map((end) => `${end}_${spot}`));
  return [
    "halfcourt_far",
    "halfcourt_near",
    ...atEnds("elbow_far", "elbow_near", "lane_baseline_far", "lane_baseline_near"),
    ...atEnds("corner_far", "corner_near"),
    "center_circle_far",
    "center_circle_near",
    ...atEnds("three_baseline_far", "three_baseline_near"),
  ];
}

export function nextToAsk(shot: Shot): string | null {
  const open = (name: string) => !(name in shot.points) && !shot.skipped.includes(name);
  return askOrder(shot.part).find(open) ?? null;
}

/** Many gyms paint a bigger ring around their logo, and a point on that is feet off. */
const CIRCLE = "12 ft wide center circle, not of a larger logo ring.";

const HINTS: [RegExp, string][] = [
  [/_corner_/, "Where the baseline and the sideline meet."],
  [/_lane_baseline_/, "Where the side of the lane (the paint) meets the baseline."],
  [/_elbow_/, "Where the free-throw line meets the side of the lane (the paint)."],
  [/_three_baseline_/, "Where the 3-point line ends at the baseline."],
  [/_three_join_/, "Where the straight part of the 3-point line in the corner starts to curve."],
  [/_hash28_/, "The short mark 28 feet from the baseline, where it touches the sideline."],
  [/_ft_circle_top$/, "The point of the free-throw circle nearest to half court."],
  [/_three_top$/, "The point of the 3-point arc nearest to half court."],
  [/^halfcourt_/, "Where the half-court line meets the sideline."],
  [/^center_circle_(near|far)$/, `Where the half-court line crosses the edge of the ${CIRCLE}`],
  [/^center_circle_/, `The edge, straight across from the middle, of the ${CIRCLE}`],
  [/^center$/, "The middle of the half-court line, inside the center circle."],
];

/** How to find a landmark in the picture. */
export function landmarkHint(name: string): string {
  const where = HINTS.find(([pattern]) => pattern.test(name))?.[1] ?? "";
  if (name.endsWith("_near")) return `${where} Near is the side closer to the camera.`;
  if (name.endsWith("_far")) return `${where} Far is the side away from the camera.`;
  return where;
}

/** The landmarks for a list to choose from, by where they are on the court. */
export function landmarkGroups(spec: CourtSpec): { label: string; names: string[] }[] {
  const names = Object.keys(landmarks(spec));
  const at = (end: string) => names.filter((name) => name.startsWith(`${end}_`));
  return [
    { label: "Left end", names: at("left") },
    { label: "Middle", names: names.filter((name) => !/^(left|right)_/.test(name)) },
    { label: "Right end", names: at("right") },
  ];
}

/** The point nearest to a click, if there is one `within` that distance. */
export function nearest(points: Landmarks, [x, y]: Point, within: number): string | null {
  let best: string | null = null;
  let distance = within;
  for (const [name, [px, py]] of Object.entries(points)) {
    const d = Math.hypot(px - x, py - y);
    if (d < distance) [best, distance] = [name, d];
  }
  return best;
}

// --- Editing ------------------------------------------------------------------------------

export interface Marks {
  shots: Shot[];
  /** Which picture is on screen; null while the coach looks for one in the video. */
  current: number | null;
  /** The landmark that the next click places. */
  asked: string | null;
  /** The marked point that the arrow keys move. */
  selected: string | null;
  /** The pictures before each change, for Undo. */
  past: { shots: Shot[]; current: number | null }[];
  /** The point being moved: all its little steps are undone at once. */
  moving: string | null;
}

export type MarksAction =
  | { type: "load"; shots: Shot[]; finding?: boolean }
  | { type: "add"; time: number }
  | { type: "drop" }
  | { type: "show"; index: number }
  | { type: "find" }
  | { type: "level"; spec: CourtSpec }
  | { type: "part"; part: Part }
  | { type: "ask"; name: string }
  | { type: "select"; name: string | null }
  | { type: "skip" }
  | { type: "place"; at: Point }
  | { type: "move"; at: Point }
  | { type: "settle" }
  | { type: "rename"; to: string }
  | { type: "remove"; name: string }
  | { type: "undo" };

/** Puts a picture on screen, asking for its next point. */
function show(shots: Shot[], current: number | null) {
  const asked = current === null ? null : nextToAsk(shots[current]);
  return { shots, current, asked, selected: null, moving: null };
}

export function startMarks(shots: Shot[], finding = false): Marks {
  return { ...show(shots, finding || shots.length === 0 ? null : 0), past: [] };
}

export function changeMarks(marks: Marks, action: MarksAction): Marks {
  const { shots, current, selected, asked } = marks;
  const past = [...marks.past, { shots, current }];

  switch (action.type) {
    case "load":
      return startMarks(action.shots, action.finding);
    case "add": {
      const known = shots.findIndex(({ time }) => sameTime(time, action.time));
      if (known >= 0) return { ...marks, ...show(shots, known) };
      // Most cameras that need a second picture have turned to the other end.
      const last = shots.at(-1)?.part;
      const part = last === "right" ? "left" : last === "left" ? "right" : "both";
      const added: Shot[] = [...shots, { time: action.time, part, points: {}, skipped: [] }];
      return { ...show(added, shots.length), past };
    }
    case "show":
      return { ...marks, ...show(shots, action.index) };
    case "find":
      return { ...marks, ...show(shots, null) };
    case "level": {
      // Not every level has every landmark. Without undo, which would bring them back.
      const known = landmarks(action.spec);
      const keep = shots.map((shot) => ({
        ...shot,
        points: Object.fromEntries(Object.entries(shot.points).filter(([name]) => name in known)),
      }));
      return { ...show(keep, current), past: [] };
    }
    case "settle":
      return { ...marks, moving: null };
    case "undo": {
      const before = marks.past.at(-1);
      if (!before) return marks;
      return { ...show(before.shots, before.current), past: marks.past.slice(0, -1) };
    }
  }

  // Everything below is about the picture on screen.
  if (current === null) return marks;
  const shot = shots[current];
  const put = (change: Partial<Shot>) =>
    shots.map((other, i) => (i === current ? { ...other, ...change } : other));

  switch (action.type) {
    case "drop": {
      const left = shots.filter((_, i) => i !== current);
      return { ...show(left, left.length > 0 ? Math.max(0, current - 1) : null), past };
    }
    case "part":
      return { ...marks, ...show(put({ part: action.part }), current) };
    case "ask":
      return action.name in shot.points
        ? { ...marks, selected: action.name, moving: null }
        : { ...marks, asked: action.name, selected: null, moving: null };
    case "select":
      return { ...marks, selected: action.name, moving: null };
    case "skip": {
      if (!asked) return marks;
      const skipped = [...shot.skipped, asked];
      return { ...show(put({ skipped, part: partSeen({ ...shot, skipped }) }), current), past };
    }
    case "place": {
      if (!asked) return marks;
      const next = put({
        points: { ...shot.points, [asked]: action.at },
        skipped: shot.skipped.filter((name) => name !== asked),
      });
      return { ...show(next, current), selected: asked, moving: asked, past };
    }
    case "move": {
      if (!selected) return marks;
      return {
        ...marks,
        shots: put({ points: { ...shot.points, [selected]: action.at } }),
        past: marks.moving === selected ? marks.past : past,
        moving: selected,
      };
    }
    case "rename": {
      if (!selected || action.to in shot.points) return marks;
      const next = put({
        points: Object.fromEntries(
          Object.entries(shot.points).map(([name, at]) => [name === selected ? action.to : name, at]),
        ),
        skipped: shot.skipped.filter((name) => name !== action.to),
      });
      return { ...show(next, current), selected: action.to, past };
    }
    case "remove": {
      const points = { ...shot.points };
      delete points[action.name];
      // Most likely it is about to be placed again.
      return { ...show(put({ points }), current), asked: action.name, past };
    }
  }
}

/**
 * What a picture shows, going by the points the coach can't see: after two at an end where nothing
 * is marked, while the other end has points, it isn't worth asking for the rest of that end.
 */
function partSeen({ part, points, skipped }: Shot): Part {
  if (part !== "both") return part;
  const count = (names: string[], end: Part) =>
    names.filter((name) => name.startsWith(`${end}_`)).length;
  const marked = Object.keys(points);
  const gone = (end: Part) => count(marked, end) === 0 && count(skipped, end) >= 2;
  if (gone("right") && count(marked, "left") > 0) return "left";
  if (gone("left") && count(marked, "right") > 0) return "right";
  return part;
}

function sameTime(a: number, b: number): boolean {
  return Math.abs(a - b) < 1e-3;
}

/** The pictures and points of an earlier check, to carry on from. */
export function shotsFrom(keyframes: CourtKeyframe[]): Shot[] {
  return keyframes.map(({ timestamp_s, landmarks: points }) => {
    const names = Object.keys(points);
    const left = names.some((name) => name.startsWith("left_"));
    const right = names.some((name) => name.startsWith("right_"));
    return {
      time: timestamp_s,
      part: left === right ? "both" : left ? "left" : "right",
      points,
      skipped: [],
    };
  });
}

/** Work that hasn't been checked yet. The browser keeps it in case the page is left or reloaded. */
export interface Draft {
  /** Null until chosen. A guess would be easy to miss, and no picture can be added before. */
  level: CourtLevel | null;
  typed: string;
  measure: boolean;
  shots: Shot[];
}

/** Where a draft is kept. It changes what the last check had, so it is of no use after the next. */
export function draftKey(videoId: string, lastCheck: string | null): string {
  return `next-up:court:${videoId}:${lastCheck ?? "new"}`;
}

// --- What is missing ----------------------------------------------------------------------

/** Points that spread less than this, in feet, across their narrow direction are on one line. */
const NARROW_FT = 3;

/** Whether the points lie nearly on one line of the court, which says nothing about the rest. */
export function onOneLine(points: Landmarks, spec: CourtSpec): boolean {
  const court = landmarks(spec);
  const at = Object.keys(points).map((name) => court[name]);
  const n = at.length;
  const mx = at.reduce((sum, [x]) => sum + x, 0) / n;
  const my = at.reduce((sum, [, y]) => sum + y, 0) / n;
  let [xx, yy, xy] = [0, 0, 0];
  for (const [x, y] of at) {
    xx += (x - mx) ** 2 / n;
    yy += (y - my) ** 2 / n;
    xy += ((x - mx) * (y - my)) / n;
  }
  // The smaller eigenvalue of the covariance: the variance across the narrow direction.
  return (xx + yy) / 2 - Math.hypot((xx - yy) / 2, xy) < NARROW_FT ** 2;
}

/** Why the points can't be checked yet, in words, or null when they can. */
export function whatIsMissing(shots: Shot[], spec: CourtSpec): string | null {
  const count = ({ points }: Shot) => Object.keys(points).length;
  const points = (n: number) => `${n} more ${n === 1 ? "point" : "points"}`;
  const used = shots.filter((shot) => count(shot) > 0);
  const most = Math.max(0, ...used.map(count));

  if (most < MIN_POINTS) {
    return used.length > 1
      ? `One of your pictures needs at least ${MIN_POINTS} points: ${points(MIN_POINTS - most)}.`
      : `Mark ${points(MIN_POINTS - most)}, spread out over the court.`;
  }
  const few = used.find((shot) => count(shot) < MIN_POINTS_MORE);
  if (few) {
    return `The picture at ${formatTime(few.time)} needs ${points(MIN_POINTS_MORE - count(few))}, or remove it.`;
  }
  const line = used.find((shot) => onOneLine(shot.points, spec));
  if (line) {
    const where = used.length > 1 ? `The points in the picture at ${formatTime(line.time)}` : "Your points";
    return `${where} are nearly all on one line. Add some away from it, such as an elbow or a corner.`;
  }
  return null;
}

/** Twice the area of a triangle, negative when its corners go around the other way. */
function turn([ax, ay]: Point, [bx, by]: Point, [cx, cy]: Point): number {
  return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
}

/** The smallest height of a triangle: how far it is from being a line. */
function thickness(a: Point, b: Point, c: Point): number {
  const side = (p: Point, q: Point) => Math.hypot(p[0] - q[0], p[1] - q[1]);
  return Math.abs(turn(a, b, c)) / Math.max(side(a, b), side(b, c), side(a, c), 1e-9);
}

/** A wide-angle lens bends lines, so thinner triangles can turn over with nothing wrong. */
const THIN_FT = 8;
const THIN_PICTURE = 0.012; // of the picture's width

/**
 * Points whose names look mixed up, such as near and far. Seen from above, any three points of a
 * floor go around the same way as on the court. Where they don't, one of them is in a wrong place.
 */
export function mixedUp(points: Landmarks, spec: CourtSpec, pictureWidth: number): string[] {
  const court = landmarks(spec);
  const names = Object.keys(points);
  const count = (at: Landmarks, among: string[]) => {
    let wrong = 0;
    let all = 0;
    among.forEach((first, i) =>
      among.slice(i + 1).forEach((second, j) =>
        among.slice(i + j + 2).forEach((third) => {
          const real = [court[first], court[second], court[third]] as const;
          const seen = [at[first], at[second], at[third]] as const;
          if (thickness(...real) < THIN_FT) return;
          if (thickness(...seen) < THIN_PICTURE * pictureWidth) return;
          all++;
          // y points up on the court and down in the picture.
          if (turn(...real) > 0 === turn(...seen) > 0) wrong++;
        }),
      ),
    );
    return { wrong, all };
  };

  const { wrong, all } = count(points, names);
  if (wrong === 0) return [];
  if (wrong > 0.8 * all) return names; // left and right, or near and far, are all swapped
  const alone = names.filter((name) => count(points, names.filter((n) => n !== name)).wrong === 0);
  if (alone.length > 0) return alone;
  const swapped = names.filter((a) =>
    names.some((b) => b !== a && count({ ...points, [a]: points[b], [b]: points[a] }, names).wrong === 0),
  );
  return swapped.length > 0 ? swapped : names;
}

// --- The picture on screen ----------------------------------------------------------------

export interface Size {
  width: number;
  height: number;
}

function inside(size: Size, [x, y]: Point): Point {
  // A tenth of a pixel is finer than anybody clicks.
  const tidy = (value: number, end: number) =>
    Math.round(Math.min(Math.max(value, 0), end - 1) * 10) / 10;
  return [tidy(x, size.width), tidy(y, size.height)];
}

/** Where a click on the screen is in the source video. `box` is the picture on the screen. */
export function toSource(
  clientX: number,
  clientY: number,
  box: { left: number; top: number; width: number; height: number },
  size: Size,
): Point {
  return inside(size, [
    ((clientX - box.left) / box.width) * size.width,
    ((clientY - box.top) / box.height) * size.height,
  ]);
}

const ARROWS: Record<string, Point> = {
  ArrowLeft: [-1, 0],
  ArrowRight: [1, 0],
  ArrowUp: [0, -1],
  ArrowDown: [0, 1],
};

/** Where an arrow key takes a point: one pixel of the video, or a bigger step with Shift. */
export function arrowStep([x, y]: Point, key: string, big: boolean, size: Size): Point | null {
  if (!(key in ARROWS)) return null;
  const step = big ? Math.round(size.width / 60) : 1;
  return inside(size, [x + ARROWS[key][0] * step, y + ARROWS[key][1] * step]);
}

/** How much the close-up enlarges, in screen pixels per video pixel. */
export function closeUpZoom(screenWidth: number, size: Size): number {
  return Math.max((4 * screenWidth) / size.width, 2);
}

// --- Length -------------------------------------------------------------------------------

export const LENGTH_FT = { over: 60, upTo: 100 };

/** What the coach typed, in feet; null if that can't be a court. */
export function parseLength(text: string): number | null {
  const feet = Number(text.trim().replace(",", "."));
  return feet > LENGTH_FT.over && feet <= LENGTH_FT.upTo ? feet : null;
}

export function formatFeet(feet: number): string {
  return `${Number(feet.toFixed(1))} ft`;
}

/** "High school" in the middle of a sentence. */
export function levelWord(level: CourtLevel): string {
  const { label } = LEVELS[level];
  return level === "nba" ? label : label.toLowerCase();
}

/** How long a solved court is, and how we know. */
export function lengthNote(
  level: CourtLevel,
  { length_ft, length_source }: NonNullable<CourtCalibration["court"]>,
): string {
  const length = formatFeet(length_ft);
  switch (length_source) {
    case "measured":
      return `This floor is ${length} long, measured from its lines.`;
    case "given":
      return `This uses the length you gave: ${length}.`;
    case "standard":
      return `We couldn't measure how long this floor is from your pictures, so this uses the usual ${levelWord(level)} length, ${length}. If you know that your floor is longer or shorter, change the points and type in its length.`;
  }
}

// --- The check ----------------------------------------------------------------------------

export function courtRequest(
  shots: Shot[],
  level: CourtLevel,
  lengthFt: number | null,
  size: Size,
): CourtRequest {
  return {
    level,
    length_ft: lengthFt,
    image_size: [size.width, size.height],
    keyframes: shots
      .filter(({ points }) => Object.keys(points).length > 0)
      .map(({ time, points }) => ({ timestamp_s: time, landmarks: points })),
    saved_court_id: null,
  };
}

/** What the page shows: the points to edit, the wait for an answer, or the solved court. */
export type Step = "mark" | "checking" | "result";

export function stepOf(calibration: CourtCalibration | null, editing: boolean): Step {
  if (editing || !calibration) return "mark";
  if (calibration.status === "checking") return "checking";
  return calibration.status === "ready" ? "result" : "mark";
}

/** The points of a picture that the last check found fault with and that haven't moved since. */
export function flaggedPoints(calibration: CourtCalibration | null, shot: Shot): string[] {
  const checked = calibration?.keyframes.find(({ timestamp_s }) => sameTime(timestamp_s, shot.time));
  if (!calibration || !checked) return [];
  const names = calibration.problems
    .filter(({ timestamp_s }) => timestamp_s === null || sameTime(timestamp_s, shot.time))
    .flatMap((problem) => problem.landmarks);
  return [...new Set(names)].filter((name) => {
    const before = checked.landmarks[name];
    const now = shot.points[name];
    return before && now && Math.hypot(before[0] - now[0], before[1] - now[1]) < 0.05;
  });
}

/** What a check found wrong, in words. The server can have several reasons for the same advice. */
export function problemMessages({ problems, length_ft }: CourtCalibration): string[] {
  return [...new Set(problems.map((problem) => problemMessage(problem, length_ft)))];
}

/** What a check found wrong and what to do about it. ``typedLength``: the one it was given. */
export function problemMessage(problem: CourtProblem, typedLength: number | null): string {
  const { code, timestamp_s, landmarks: names, better_level, better_length_ft } = problem;
  const where = timestamp_s === null ? "" : ` in the picture at ${formatTime(timestamp_s)}`;
  switch (code) {
    case "too_few_landmarks":
      return `There aren't enough points${where}. Mark at least ${MIN_POINTS}, spread out over the court.`;
    case "landmarks_bunched":
      return `The points${where} are too close together or nearly on one line. Add some that are far from the others.`;
    case "landmark_misplaced":
      return names.length > 0
        ? `These points${where} don't fit with the others: ${names.map(landmarkLabel).join("; ")}. Check that each is in the right spot, and that left and right, or near and far, aren't mixed up.`
        : `Some points${where} don't fit with the others. Check that left and right, or near and far, aren't mixed up.`;
    case "lines_do_not_fit":
      if (better_length_ft !== null && typedLength === null) {
        return `This court looks about ${Math.round(better_length_ft)} ft long, but your pictures don't show it clearly enough to be sure. If you know its length, type it in. If not, add a picture that shows halfcourt and one end.`;
      }
      if (better_length_ft !== null) {
        return `The length you typed in doesn't match the painted lines. This court looks ${formatFeet(better_length_ft)} long. Have it measured instead.`;
      }
      return `With these points${where}, the court doesn't land on the painted lines. Check each point in the close-up, and whether the court lines you chose are the right kind. If the floor has several sets of lines, follow the basketball lines.${typedLength === null ? "" : " Or have the length measured."}`;
    case "wrong_level":
      return better_level
        ? `The painted lines look like ${levelWord(better_level)} lines.`
        : "We can't tell which kind of court this is. Check the kind you chose, and add a picture that shows a three-point line and lane clearly.";
    case "frame_not_found":
      return `We couldn't read ${timestamp_s === null ? "one of your pictures" : `the picture at ${formatTime(timestamp_s)}`} from the video. Remove it and choose another moment.`;
    case "saved_court_not_found":
      return "The saved court doesn't fit this video. The camera may have been in a different place. Mark the points yourself this time.";
  }
}

// --- After mapping ------------------------------------------------------------------------

type Mapping = NonNullable<CourtCalibration["mapping"]>;

export function mappedNote({ mapped_fraction }: Mapping): string {
  // Never rounded up: 100% has to mean that nothing is missing.
  return `The court is mapped for ${Math.floor(mapped_fraction * 100 + 1e-9)}% of the video.`;
}

/** The time without a mapping that marking more points can't bring back. */
export function lostNote({ gaps }: Mapping): string | null {
  const lost = gaps
    .filter(({ reason }) => reason !== "drifted")
    .reduce((sum, { start_s, end_s }) => sum + end_s - start_s, 0);
  if (lost < 1) return null;
  return `For ${formatDuration(lost)}, the video doesn't show this view of the court, as in close-ups and replays. That's normal.`;
}

/** The moments where marking one more picture can help, longest first. */
export function driftedGaps({ gaps }: Mapping): CourtGap[] {
  return gaps
    .filter(({ reason }) => reason === "drifted")
    .sort((a, b) => b.end_s - b.start_s - (a.end_s - a.start_s));
}
