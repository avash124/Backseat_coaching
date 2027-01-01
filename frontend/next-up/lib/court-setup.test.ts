import { describe, expect, it } from "vitest";

import type { CourtCalibration, CourtProblem, Landmarks } from "@/lib/api";
import { courtSpec, landmarks, type Point } from "@/lib/court";
import {
  arrowStep,
  askOrder,
  changeMarks,
  closeUpZoom,
  courtRequest,
  draftKey,
  driftedGaps,
  flaggedPoints,
  landmarkGroups,
  landmarkHint,
  lengthNote,
  lostNote,
  mappedNote,
  mixedUp,
  nearest,
  nextToAsk,
  parseLength,
  problemMessage,
  problemMessages,
  shotsFrom,
  startMarks,
  stepOf,
  toSource,
  whatIsMissing,
  type Marks,
  type MarksAction,
  type Shot,
} from "@/lib/court-setup";

const HS = courtSpec("hs");
const SIZE = { width: 1920, height: 1080 };

/** What a camera above the near sideline sees. */
function project([x, y]: Point): Point {
  const depth = 65 + y;
  return [960 + (1400 * x) / depth, 100 + 28_000 / depth];
}

function seen(...names: string[]): Landmarks {
  const court = landmarks(courtSpec("ncaa"));
  return Object.fromEntries(names.map((name) => [name, project(court[name])]));
}

function shot(points: Landmarks, change: Partial<Shot> = {}): Shot {
  return { time: 10, part: "right", points, skipped: [], ...change };
}

const SPREAD = [
  "halfcourt_far",
  "halfcourt_near",
  "right_elbow_far",
  "right_elbow_near",
  "right_lane_baseline_far",
  "right_corner_far",
];

function after(marks: Marks, ...actions: MarksAction[]): Marks {
  return actions.reduce(changeMarks, marks);
}

describe("askOrder", () => {
  it.each(["hs", "ncaa", "nba"] as const)("asks for landmarks that a %s court has", (level) => {
    const names = Object.keys(landmarks(courtSpec(level)));
    for (const part of ["left", "right", "both"] as const) {
      const order = askOrder(part);
      expect(names).toEqual(expect.arrayContaining(order));
      expect(new Set(order).size).toBe(order.length);
    }
  });

  it("starts with points that together are enough to check", () => {
    for (const part of ["left", "right", "both"] as const) {
      const points = seen(...askOrder(part).slice(0, 6));
      expect(whatIsMissing([shot(points)], HS)).toBeNull();
    }
  });

  it("leaves the other end alone when it isn't in the picture", () => {
    expect(askOrder("left").filter((name) => name.startsWith("right_"))).toEqual([]);
  });

  it("goes past what is marked or can't be seen", () => {
    const [first, second, third] = askOrder("right");
    expect(nextToAsk(shot({ [first]: [1, 1] }, { skipped: [second] }))).toBe(third);
    expect(nextToAsk(shot({}, { skipped: askOrder("right") }))).toBeNull();
  });
});

describe("landmark words", () => {
  it("explains every landmark, and which side is meant", () => {
    for (const name of Object.keys(landmarks(courtSpec("ncaa")))) {
      const hint = landmarkHint(name);
      expect(hint).toMatch(/^(Where|The) /);
      expect(hint.includes("closer to the camera")).toBe(name.endsWith("_near"));
      expect(hint.includes("away from the camera")).toBe(name.endsWith("_far"));
    }
  });

  it("warns of logo rings, which are bigger than the center circle", () => {
    for (const side of ["near", "far", "left", "right"]) {
      expect(landmarkHint(`center_circle_${side}`)).toMatch(/12 ft wide .*not of a larger logo ring/);
    }
    expect(landmarkHint("halfcourt_far")).not.toContain("logo");
  });

  it("lists every landmark once", () => {
    const listed = landmarkGroups(HS).flatMap(({ names }) => names);
    expect(listed.sort()).toEqual(Object.keys(landmarks(HS)).sort());
  });
});

describe("marking", () => {
  const start = after(startMarks([]), { type: "add", time: 10 }, { type: "part", part: "right" });
  const [first, second] = askOrder("right");

  it("begins with looking for a picture, and continues earlier work otherwise", () => {
    expect(startMarks([])).toMatchObject({ current: null, asked: null });
    expect(startMarks([shot({ [first]: [5, 5] })])).toMatchObject({ current: 0, asked: second });
    expect(startMarks([shot({})], true).current).toBeNull();
  });

  it("places the point that is asked for, selects it and asks for the next", () => {
    const marks = after(start, { type: "place", at: [100, 200] });
    expect(marks.shots[0].points).toEqual({ [first]: [100, 200] });
    expect(marks).toMatchObject({ selected: first, asked: second });
  });

  it("places a point chosen on the diagram, also one that was skipped", () => {
    const marks = after(
      start,
      { type: "skip" },
      { type: "ask", name: first },
      { type: "place", at: [1, 2] },
    );
    expect(marks.shots[0]).toMatchObject({ points: { [first]: [1, 2] }, skipped: [] });
    expect(marks.asked).toBe(second);
  });

  it("stops asking about an end of the court that isn't in the picture", () => {
    const both = after(startMarks([]), { type: "add", time: 10 });
    const click: MarksAction = { type: "place", at: [1, 1] };
    const skip: MarksAction = { type: "skip" };
    // Asked for in turn: two of half court, then left, right, left, right.
    const once = after(both, click, skip, click, skip);
    expect(once.shots[0].part).toBe("both"); // a player may have stood on that one point
    const twice = after(once, click, skip);
    expect(twice.shots[0].part).toBe("left");
    expect(twice.asked).toBe("left_lane_baseline_far");
    expect(after(twice, { type: "undo" }).shots[0].part).toBe("both");
    expect(after(both, click, skip, skip, click, skip).shots[0].part).toBe("right");
    // With nothing marked at either end, there is no telling which one it is.
    expect(after(both, click, skip, skip, skip, skip, skip).shots[0].part).toBe("both");
  });

  it("selects a marked point instead of asking for it again", () => {
    const marks = after(
      start,
      { type: "place", at: [1, 2] },
      { type: "select", name: null },
      { type: "ask", name: first },
    );
    expect(marks).toMatchObject({ selected: first, asked: second });
  });

  it("undoes a whole move at once, and then the click before it", () => {
    let marks = after(start, { type: "place", at: [1, 1] }, { type: "settle" });
    marks = after(marks, { type: "move", at: [2, 1] }, { type: "move", at: [3, 1] });
    marks = after(marks, { type: "undo" });
    expect(marks.shots[0].points).toEqual({ [first]: [1, 1] });
    marks = after(marks, { type: "undo" });
    expect(marks.shots[0].points).toEqual({});
    expect(marks.asked).toBe(first);
  });

  it("takes a drag that starts with the click as one step", () => {
    const marks = after(
      start,
      { type: "place", at: [1, 1] },
      { type: "move", at: [2, 1] },
      { type: "undo" },
    );
    expect(marks.shots[0].points).toEqual({});
  });

  it("gives a point another name without moving it", () => {
    const marks = after(
      start,
      { type: "place", at: [1, 1] },
      { type: "rename", to: "right_corner_near" },
    );
    expect(marks.shots[0].points).toEqual({ right_corner_near: [1, 1] });
    expect(marks).toMatchObject({ selected: "right_corner_near", asked: first });
  });

  it("never gives two points the same name", () => {
    const marks = after(start, { type: "place", at: [1, 1] }, { type: "place", at: [9, 9] });
    expect(after(marks, { type: "rename", to: first })).toBe(marks);
  });

  it("asks again for a point that was removed", () => {
    const marks = after(
      start,
      { type: "place", at: [1, 1] },
      { type: "ask", name: "center" },
      { type: "place", at: [2, 2] },
      { type: "remove", name: "center" },
    );
    expect(marks.shots[0].points).toEqual({ [first]: [1, 1] });
    expect(marks).toMatchObject({ asked: "center", selected: null });
  });

  it("adds a picture of the other end, and goes back to one it already has", () => {
    const two = after(start, { type: "find" }, { type: "add", time: 60 });
    expect(two).toMatchObject({ current: 1 });
    expect(two.shots.map(({ part }) => part)).toEqual(["right", "left"]);
    const again = after(two, { type: "find" }, { type: "add", time: 10.0000004 });
    expect(again.current).toBe(0);
    expect(again.shots).toHaveLength(2);
  });

  it("removes a picture, and undo brings it back with its points", () => {
    const marks = after(start, { type: "place", at: [1, 1] }, { type: "drop" });
    expect(marks).toMatchObject({ shots: [], current: null });
    expect(after(marks, { type: "undo" }).shots[0].points).toEqual({ [first]: [1, 1] });
  });

  it("drops landmarks that the new level doesn't have, for good", () => {
    const join = "right_three_join_far";
    const marks = after(
      startMarks([shot({ [join]: [1, 1], center: [2, 2] })]),
      { type: "level", spec: HS },
      { type: "undo" },
    );
    expect(marks.shots[0].points).toEqual({ center: [2, 2] });
  });

  it("keeps unchecked work apart by game and by the check that it changes", () => {
    const keys = [draftKey("a", null), draftKey("a", "c1"), draftKey("a", "c2"), draftKey("b", null)];
    expect(new Set(keys).size).toBe(4);
  });

  it("knows from earlier points what a picture shows", () => {
    const parts = shotsFrom([
      { timestamp_s: 1, landmarks: { center: [1, 1], left_corner_far: [1, 1] } },
      { timestamp_s: 2, landmarks: { right_corner_far: [1, 1] } },
      { timestamp_s: 3, landmarks: { right_corner_far: [1, 1], left_corner_far: [1, 1] } },
      { timestamp_s: 4, landmarks: { center: [1, 1] } },
    ]).map(({ part }) => part);
    expect(parts).toEqual(["left", "right", "both", "both"]);
  });
});

describe("whatIsMissing", () => {
  it("counts down to six points", () => {
    expect(whatIsMissing([], HS)).toContain("6 more points");
    expect(whatIsMissing([shot(seen(...SPREAD.slice(0, 5)))], HS)).toContain("1 more point,");
    expect(whatIsMissing([shot(seen(...SPREAD))], HS)).toBeNull();
  });

  it("doesn't take points on one line for a court", () => {
    const line = seen(
      "halfcourt_far",
      "halfcourt_near",
      "center",
      "center_circle_far",
      "center_circle_near",
      "center_circle_left",
    );
    expect(whatIsMissing([shot(line)], HS)).toContain("nearly all on one line");
  });

  it("needs fewer points in further pictures, and ignores empty ones", () => {
    const full = shot(seen(...SPREAD));
    const more = (n: number) => shot(seen(...SPREAD.slice(0, n)), { time: 75 });
    expect(whatIsMissing([full, more(0)], HS)).toBeNull();
    expect(whatIsMissing([full, more(3)], HS)).toContain("picture at 1:15 needs 1 more point");
    expect(whatIsMissing([full, more(4)], HS)).toBeNull();
    expect(whatIsMissing([more(4), more(4)], HS)).toContain("One of your pictures");
  });
});

describe("mixedUp", () => {
  const good = seen(...SPREAD, "center_circle_near", "right_corner_near");
  const swap = (a: string, b: string) => ({ ...good, [a]: good[b], [b]: good[a] });

  it("finds nothing wrong with a right set of points, whatever the length", () => {
    expect(mixedUp(good, HS, 1920)).toEqual([]);
    expect(mixedUp(good, courtSpec("ncaa"), 1920)).toEqual([]);
  });

  it("finds nothing wrong in a real wide-angle picture", () => {
    // The committed clicks of g001, and two corners read off the same picture.
    const points: Landmarks = {
      halfcourt_far: [459, 218],
      halfcourt_near: [471, 962],
      center_circle_far: [460, 338],
      center_circle_near: [461, 466],
      right_elbow_far: [932, 364],
      right_elbow_near: [1040, 481],
      right_corner_near: [1553, 697],
      right_three_baseline_near: [1480, 637],
    };
    expect(mixedUp(points, courtSpec("hs", 85.75), 1920)).toEqual([]);
  });

  it.each([-30, 30])("accepts a sideline that the lens bends by %i pixels", (bend) => {
    const { right_hash28_near: [x, y] } = seen("right_hash28_near");
    expect(mixedUp({ ...good, right_hash28_near: [x, y + bend] }, HS, 1920)).toEqual([]);
  });

  it("names two points with each other's names", () => {
    const found = mixedUp(swap("right_corner_far", "right_corner_near"), HS, 1920);
    expect(found).toEqual(expect.arrayContaining(["right_corner_far", "right_corner_near"]));
    expect(found.length).toBeLessThan(Object.keys(good).length);
  });

  it("names a single point that is far off", () => {
    const off = { ...good, right_corner_near: [200, 150] as Point };
    expect(mixedUp(off, HS, 1920)).toEqual(["right_corner_near"]);
  });

  it("names every point when left and right are swapped", () => {
    const mirrored = Object.fromEntries(
      Object.entries(good).map(([name, at]) => [name.replace("right", "left"), at]),
    );
    expect(mixedUp(mirrored, HS, 1920)).toEqual(Object.keys(mirrored));
  });
});

describe("the picture on screen", () => {
  const box = { left: 20, top: 100, width: 640, height: 360 };

  it("finds the source pixel of a click, whatever the size on screen", () => {
    expect(toSource(20, 100, box, SIZE)).toEqual([0, 0]);
    expect(toSource(340, 280, box, SIZE)).toEqual([960, 540]);
    expect(toSource(20.5, 100, box, SIZE)).toEqual([1.5, 0]);
  });

  it("stays inside the picture when a drag leaves it", () => {
    expect(toSource(-50, 5000, box, SIZE)).toEqual([0, 1079]);
  });

  it("moves by a pixel with an arrow key, and further with Shift", () => {
    expect(arrowStep([10, 10], "ArrowRight", false, SIZE)).toEqual([11, 10]);
    expect(arrowStep([10, 10], "ArrowUp", false, SIZE)).toEqual([10, 9]);
    expect(arrowStep([100, 100], "ArrowDown", true, SIZE)).toEqual([100, 132]);
    expect(arrowStep([0, 0], "ArrowLeft", true, SIZE)).toEqual([0, 0]);
    expect(arrowStep([0, 0], "Enter", false, SIZE)).toBeNull();
  });

  it("grabs the nearest point within reach", () => {
    const points: Landmarks = { a: [100, 100], b: [112, 100] };
    expect(nearest(points, [108, 100], 10)).toBe("b");
    expect(nearest(points, [150, 100], 10)).toBeNull();
  });

  it("enlarges the close-up also on a phone, where the picture is tiny", () => {
    expect(closeUpZoom(343, SIZE)).toBe(2);
    expect(closeUpZoom(960, { width: 640, height: 360 })).toBe(6);
  });
});

describe("length", () => {
  it.each([
    ["84", 84],
    [" 85.75 ", 85.75],
    ["85,5", 85.5],
    ["100", 100],
    ["60", null],
    ["100.5", null],
    ["", null],
    ["about 84", null],
  ])("reads %j as %j", (text, feet) => {
    expect(parseLength(text)).toBe(feet);
  });

  it("says where the length comes from", () => {
    const note = (length_source: "measured" | "given" | "standard") =>
      lengthNote("hs", { length_ft: 85.75, width_ft: 50, length_source });
    expect(note("measured")).toMatch(/85\.8 ft long, measured/);
    expect(note("given")).toContain("you gave");
    expect(note("standard")).toContain("usual high school length");
  });
});

function calibration(change: Partial<CourtCalibration>): CourtCalibration {
  return {
    id: "c",
    status: "ready",
    created_at: "2026-12-30T00:00:00Z",
    applied: false,
    level: "hs",
    length_ft: null,
    keyframes: [],
    saved_court_id: null,
    problems: [],
    preview: [],
    court: null,
    mapping: null,
    ...change,
  };
}

describe("the check", () => {
  it("sends the marked pictures in source pixels", () => {
    const points = seen(...SPREAD);
    expect(courtRequest([shot(points), shot({}, { time: 20 })], "ncaa", null, SIZE)).toEqual({
      level: "ncaa",
      length_ft: null,
      image_size: [1920, 1080],
      keyframes: [{ timestamp_s: 10, landmarks: points }],
      saved_court_id: null,
    });
  });

  it.each([
    [null, "mark"],
    ["checking", "checking"],
    ["ready", "result"],
    ["rejected", "mark"],
    ["failed", "mark"],
  ] as const)("shows for a check that is %s: %s", (status, step) => {
    expect(stepOf(status && calibration({ status }), false)).toBe(step);
    expect(stepOf(status && calibration({ status }), true)).toBe("mark");
  });

  it("flags the points a problem names until they are moved", () => {
    const problem: CourtProblem = {
      code: "landmark_misplaced",
      timestamp_s: 10,
      landmarks: ["center", "halfcourt_far"],
      better_level: null, better_length_ft: null,
    };
    const points: Landmarks = { center: [5, 5], halfcourt_far: [6, 6] };
    const rejected = calibration({
      status: "rejected",
      problems: [problem],
      keyframes: [
        { timestamp_s: 10, landmarks: points },
        { timestamp_s: 20, landmarks: points },
      ],
    });
    expect(flaggedPoints(rejected, shot(points))).toEqual(["center", "halfcourt_far"]);
    expect(flaggedPoints(rejected, shot({ ...points, center: [5, 6] }))).toEqual(["halfcourt_far"]);
    expect(flaggedPoints(rejected, shot(points, { time: 20 }))).toEqual([]);
    expect(flaggedPoints(null, shot(points))).toEqual([]);
  });

  const CODES: CourtProblem["code"][] = [
    "too_few_landmarks",
    "landmarks_bunched",
    "landmark_misplaced",
    "lines_do_not_fit",
    "wrong_level",
    "frame_not_found",
    "saved_court_not_found",
  ];
  it.each(CODES)("has plain words for %s", (code) => {
    const problem = { code, timestamp_s: 75, landmarks: ["right_elbow_near"], better_level: null, better_length_ft: null };
    for (const variant of [problem, { ...problem, timestamp_s: null, landmarks: [] }]) {
      const text = problemMessage(variant, null);
      expect(text).toMatch(/^[A-Z].*\.$/);
      expect(text).not.toMatch(/_|landmark|null|undefined/);
    }
  });

  it("says the same thing only once, and talks of a typed length only if there was one", () => {
    const problem: CourtProblem = {
      code: "lines_do_not_fit",
      timestamp_s: null,
      landmarks: [],
      better_level: null, better_length_ft: null,
    };
    const rejected = calibration({ status: "rejected", problems: [problem, { ...problem }] });
    const [message, ...more] = problemMessages(rejected);
    expect(more).toEqual([]);
    expect(message).toContain("the court lines you chose");
    expect(message).not.toContain("length");
    expect(problemMessages({ ...rejected, length_ft: 84 })[0]).toContain("have the length measured");
  });

  it("names the points and the picture, and the level that fits", () => {
    const problem = { timestamp_s: 75, landmarks: ["right_elbow_near"], better_level: null, better_length_ft: null };
    const misplaced = problemMessage({ ...problem, code: "landmark_misplaced" }, null);
    expect(misplaced).toContain("Right elbow, near side");
    expect(misplaced).toContain("1:15");
    expect(
      problemMessage({ ...problem, code: "wrong_level", better_level: "ncaa" }, null),
    ).toContain("college lines");
    expect(problemMessage({ ...problem, code: "wrong_level" }, null)).toContain("add a picture");
    const length = { ...problem, code: "lines_do_not_fit" as const, better_length_ft: 85.7 };
    expect(problemMessage(length, 92)).toMatch(/you typed in.*85\.7 ft/);
    expect(problemMessage(length, null)).toMatch(/about 86 ft.*type it in/);
  });
});

describe("after mapping", () => {
  const mapping: NonNullable<CourtCalibration["mapping"]> = {
    mapped_fraction: 0.999,
    gaps: [
      { start_s: 10, end_s: 12, reason: "drifted" },
      { start_s: 20, end_s: 80, reason: "no_court_in_view" },
      { start_s: 90, end_s: 95, reason: "drifted" },
      { start_s: 100, end_s: 120, reason: "other_view" },
    ],
  };

  it("doesn't claim more than was mapped", () => {
    expect(mappedNote(mapping)).toContain("99%");
    expect(mappedNote({ ...mapping, mapped_fraction: 1 })).toContain("100%");
    expect(mappedNote({ ...mapping, mapped_fraction: 0.29 })).toContain("29%");
  });

  it("offers only the gaps that marking can repair, longest first", () => {
    expect(driftedGaps(mapping).map(({ start_s }) => start_s)).toEqual([90, 10]);
    expect(lostNote(mapping)).toContain("1 min");
    expect(lostNote({ ...mapping, gaps: mapping.gaps.slice(0, 1) })).toBeNull();
  });
});
