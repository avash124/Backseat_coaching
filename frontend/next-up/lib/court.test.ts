import { describe, expect, it } from "vitest";

import {
  LEVELS,
  courtLines,
  courtPaths,
  courtSpec,
  courtToSvg,
  courtViewBox,
  landmarkLabel,
  landmarks,
  type CourtSpec,
  type Point,
} from "@/lib/court";
// Written from backend/tracking/court_model.py by tracking/tests/test_court_fixture.py.
import fixture from "@/lib/fixtures/court.json";

const LEVEL_NAMES = ["hs", "ncaa", "nba"] as const;
const courts = fixture.courts.map((court) => ({
  ...court,
  name: `${court.spec.level} at ${court.spec.length_ft} ft`,
}));

/** Every number in a nested value, with where it sits, to compare floats with a tolerance. */
function numbers(value: unknown, path = ""): Record<string, number | string | null> {
  if (typeof value !== "object" || value === null) return { [path]: value as number };
  return Object.assign(
    {},
    ...Object.entries(value).map(([key, item]) => numbers(item, `${path}/${key}`)),
  );
}

function expectSame(actual: unknown, wanted: unknown) {
  const a = numbers(actual);
  const b = numbers(wanted);
  expect(Object.keys(a).sort()).toEqual(Object.keys(b).sort());
  for (const key of Object.keys(b)) {
    if (typeof b[key] === "number") expect(a[key], key).toBeCloseTo(b[key], 5);
    else expect(a[key], key).toBe(b[key]);
  }
}

describe("the court of the backend", () => {
  it.each(LEVEL_NAMES)("has the standard floor of %s", (level) => {
    expectSame(courtSpec(level), fixture.standard[level]);
    expectSame(courtSpec(level, null), fixture.standard[level]);
    expect(LEVELS[level].length_ft).toBe(fixture.standard[level].length_ft);
  });

  it.each(courts)("is the same for $name", ({ spec, landmarks: points, lines }) => {
    const ours = courtSpec(spec.level as CourtSpec["level"], spec.length_ft);
    expectSame(ours, spec);
    expectSame(landmarks(ours), points);
    expectSame(courtLines(ours), lines);
  });
});

describe("landmarkLabel", () => {
  it("has its own words for every landmark", () => {
    const names = Object.keys(landmarks(courtSpec("nba")));
    const labels = names.map(landmarkLabel);
    expect(new Set(labels).size).toBe(names.length);
    for (const label of labels) expect(label).toMatch(/^[A-Z][^_]+$/);
    expect(landmarkLabel("left_elbow_near")).toBe("Left elbow, near side");
    expect(landmarkLabel("right_three_top")).toBe("Right 3-point arc, top");
  });
});

/** Points of a path made of one M and then Ls or half-circle-or-less As: ends and arc middles. */
function pathPoints(d: string): Point[] {
  const [start, ...rest] = [...d.matchAll(/([MLA])([^MLA]+)/g)].map(([, command, numbers]) => ({
    command,
    values: numbers.trim().split(" ").map(Number),
  }));
  const points: Point[] = [start.values as Point];
  for (const { command, values } of rest) {
    const from = points.at(-1)!;
    const to = values.slice(-2) as Point;
    if (command === "A") {
      const [radius, , , large, sweep] = values;
      expect(large).toBe(0);
      const [dx, dy] = [to[0] - from[0], to[1] - from[1]];
      const chord = Math.hypot(dx, dy);
      // Sweep 0 bulges to the right of the way from one end to the other, with y pointing down.
      const bulge = radius - Math.sqrt(Math.max(radius ** 2 - (chord / 2) ** 2, 0));
      const side = sweep === 0 ? 1 : -1;
      points.push([
        (from[0] + to[0]) / 2 - (side * dy * bulge) / chord,
        (from[1] + to[1]) / 2 + (side * dx * bulge) / chord,
      ]);
    }
    points.push(to);
  }
  return points;
}

describe("courtPaths", () => {
  it.each(courts)("draws every line of $name where it is", ({ spec }) => {
    const ours = courtSpec(spec.level as CourtSpec["level"], spec.length_ft);
    const paths = courtPaths(ours);
    courtLines(ours).forEach((line, index) => {
      expect(paths[index].name).toBe(line.name);
      const wanted =
        line.kind === "segment"
          ? [line.p0, line.p1]
          : [0, 0.25, 0.5, 0.75, 1].map((share): Point => {
              const theta = line.theta0 + share * (line.theta1 - line.theta0);
              return [
                line.center[0] + line.radius * Math.cos(theta),
                line.center[1] + line.radius * Math.sin(theta),
              ];
            });
      const drawn = pathPoints(paths[index].d);
      expect(drawn).toHaveLength(wanted.length);
      wanted.forEach((point, i) => {
        const [x, y] = courtToSvg(...point);
        expect(drawn[i][0], `${line.name} x ${i}`).toBeCloseTo(x, 2);
        expect(drawn[i][1], `${line.name} y ${i}`).toBeCloseTo(y, 2);
      });
    });
  });

  it("puts the far sideline at the top, and all of the court in the drawing", () => {
    const spec = courtSpec("hs", 85.75);
    const [left, top] = courtToSvg(...landmarks(spec).left_corner_far);
    const view = courtViewBox(spec);
    expect(top).toBe(-25);
    expect(left).toBeGreaterThan(view.x);
    expect(top).toBeGreaterThan(view.y);
    expect(view.x + view.width).toBeGreaterThan(-left);
    expect(view.y + view.height).toBeGreaterThan(-top);
  });
});
