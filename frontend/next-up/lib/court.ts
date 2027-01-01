/**
 * Basketball court geometry in feet: the port of backend/tracking/court_model.py, which explains
 * the numbers. lib/fixtures/court.json, written from the Python, keeps the two the same.
 *
 * Court feet: the origin is the center of the court. x runs along the length toward the right
 * basket, y across toward the far sideline. Left, right, near and far are as the camera sees them,
 * so the near sideline is y = -width / 2.
 */

import type { CourtLevel } from "@/lib/api";

export type Point = [number, number];

export interface CourtSpec {
  level: CourtLevel;
  length_ft: number;
  width_ft: number;
  lane_width_ft: number;
  /** Basket center to the 3-point arc, and to the straight lines in the corners. */
  three_radius_ft: number;
  three_corner_ft: number;
  ft_line_from_baseline_ft: number;
  basket_from_baseline_ft: number;
  circle_radius_ft: number;
  restricted_radius_ft: number | null;
}

/** What every level has in common. */
const COMMON = {
  width_ft: 50,
  ft_line_from_baseline_ft: 19,
  basket_from_baseline_ft: 5.25,
  circle_radius_ft: 6,
};

const SPECS: Record<CourtLevel, CourtSpec> = {
  hs: {
    ...COMMON,
    level: "hs",
    length_ft: 84,
    lane_width_ft: 12,
    three_radius_ft: 19.75,
    three_corner_ft: 19.75,
    restricted_radius_ft: null,
  },
  ncaa: {
    ...COMMON,
    level: "ncaa",
    length_ft: 94,
    lane_width_ft: 12,
    three_radius_ft: 22 + 1.75 / 12,
    three_corner_ft: 21 + 7.875 / 12,
    restricted_radius_ft: 4,
  },
  nba: {
    ...COMMON,
    level: "nba",
    length_ft: 94,
    lane_width_ft: 16,
    three_radius_ft: 23.75,
    three_corner_ft: 22,
    restricted_radius_ft: 4,
  },
};

/** The levels as a coach picks them, with the usual length of their floors. */
export const LEVELS: Record<CourtLevel, { label: string; length_ft: number }> = {
  hs: { label: "High school", length_ft: SPECS.hs.length_ft },
  ncaa: { label: "College", length_ft: SPECS.ncaa.length_ft },
  nba: { label: "NBA", length_ft: SPECS.nba.length_ft },
};

/** The court of a level. Its lines come from the level, but floors differ in length. */
export function courtSpec(level: CourtLevel, lengthFt?: number | null): CourtSpec {
  return { ...SPECS[level], length_ft: lengthFt ?? SPECS[level].length_ft };
}

/** How far from the baseline the straight 3-point line in the corner meets the arc. */
function threeStraightFt(spec: CourtSpec): number {
  const { three_radius_ft: r, three_corner_ft: c } = spec;
  return spec.basket_from_baseline_ft + Math.sqrt(Math.max(r * r - c * c, 0));
}

const HASH_FROM_BASELINE_FT = 28;
const ENDS = [
  ["left", -1],
  ["right", 1],
] as const;
const SIDES = [
  ["near", -1],
  ["far", 1],
] as const;

/** Points on the floor that can be told apart on film, in court feet. */
export function landmarks(spec: CourtSpec): Record<string, Point> {
  const L = spec.length_ft / 2;
  const W = spec.width_ft / 2;
  const lane = spec.lane_width_ft / 2;
  const { ft_line_from_baseline_ft: ft, circle_radius_ft: r, three_corner_ft: corner } = spec;
  const straight = threeStraightFt(spec);

  const points: Record<string, Point> = {
    center: [0, 0],
    halfcourt_near: [0, -W],
    halfcourt_far: [0, W],
    center_circle_near: [0, -r],
    center_circle_far: [0, r],
    center_circle_left: [-r, 0],
    center_circle_right: [r, 0],
  };
  for (const [end, s] of ENDS) {
    for (const [side, t] of SIDES) {
      points[`${end}_corner_${side}`] = [s * L, t * W];
      points[`${end}_lane_baseline_${side}`] = [s * L, t * lane];
      points[`${end}_elbow_${side}`] = [s * (L - ft), t * lane];
      points[`${end}_three_baseline_${side}`] = [s * L, t * corner];
      // The high-school arc is a half circle: there is no bend where the straight part ends.
      if (straight > spec.basket_from_baseline_ft + 1e-6) {
        points[`${end}_three_join_${side}`] = [s * (L - straight), t * corner];
      }
      if (L > HASH_FROM_BASELINE_FT) {
        points[`${end}_hash28_${side}`] = [s * (L - HASH_FROM_BASELINE_FT), t * W];
      }
    }
    points[`${end}_ft_circle_top`] = [s * (L - ft - r), 0];
    points[`${end}_three_top`] = [
      s * (L - spec.basket_from_baseline_ft - spec.three_radius_ft),
      0,
    ];
  }
  return points;
}

const MIDDLE_LABELS: Record<string, string> = {
  center: "Center of the court",
  halfcourt_near: "Half-court line at the near sideline",
  halfcourt_far: "Half-court line at the far sideline",
  center_circle_near: "Center circle, near side of the half-court line",
  center_circle_far: "Center circle, far side of the half-court line",
  center_circle_left: "Center circle, left edge",
  center_circle_right: "Center circle, right edge",
};

/** Each end has these, and those with a side have them near and far. */
const END_LABELS: Record<string, string> = {
  corner: "corner of the court",
  lane_baseline: "lane line at the baseline",
  elbow: "elbow",
  three_baseline: "3-point line at the baseline",
  three_join: "3-point line where it starts to curve",
  hash28: "28-foot mark on the sideline",
  ft_circle_top: "free-throw circle, top",
  three_top: "3-point arc, top",
};

/** "left_elbow_near" -> "Left elbow, near side". */
export function landmarkLabel(name: string): string {
  if (name in MIDDLE_LABELS) return MIDDLE_LABELS[name];
  const [, end, spot, side] = /^(left|right)_(.+?)(?:_(near|far))?$/.exec(name) ?? [];
  if (!(spot in END_LABELS)) return name;
  return `${end === "left" ? "Left" : "Right"} ${END_LABELS[spot]}${side ? `, ${side} side` : ""}`;
}

export type CourtLine =
  | { name: string; kind: "segment"; p0: Point; p1: Point }
  /** Counterclockwise from theta0 to theta1, in radians. */
  | { name: string; kind: "arc"; center: Point; radius: number; theta0: number; theta1: number };

/** Every painted line, in court feet. */
export function courtLines(spec: CourtSpec): CourtLine[] {
  const L = spec.length_ft / 2;
  const W = spec.width_ft / 2;
  const lane = spec.lane_width_ft / 2;
  const { ft_line_from_baseline_ft: ft, basket_from_baseline_ft: b } = spec;
  const { three_radius_ft: R, three_corner_ft: corner, circle_radius_ft: r } = spec;
  const straight = threeStraightFt(spec);

  const lines: CourtLine[] = [];
  const segment = (name: string, p0: Point, p1: Point) =>
    lines.push({ name, kind: "segment", p0, p1 });
  const arc = (name: string, center: Point, radius: number, theta0: number, theta1: number) =>
    lines.push({ name, kind: "arc", center, radius, theta0, theta1 });

  segment("sideline_near", [-L, -W], [L, -W]);
  segment("sideline_far", [-L, W], [L, W]);
  segment("halfcourt", [0, -W], [0, W]);
  arc("center_circle", [0, 0], r, 0, 2 * Math.PI);
  for (const [end, s] of ENDS) {
    segment(`baseline_${end}`, [s * L, -W], [s * L, W]);
    for (const [side, t] of SIDES) {
      segment(`${end}_lane_${side}`, [s * L, t * lane], [s * (L - ft), t * lane]);
      segment(`${end}_three_corner_${side}`, [s * L, t * corner], [s * (L - straight), t * corner]);
    }
    segment(`${end}_ft_line`, [s * (L - ft), -lane], [s * (L - ft), lane]);
    // The arcs open toward midcourt.
    const facing = s > 0 ? Math.PI : 0;
    const quarter = Math.PI / 2;
    arc(`${end}_ft_circle`, [s * (L - ft), 0], r, facing - quarter, facing + quarter);
    const alpha = Math.asin(Math.min(corner / R, 1));
    const basket: Point = [s * (L - b), 0];
    arc(`${end}_three_arc`, basket, R, facing - alpha, facing + alpha);
    if (spec.restricted_radius_ft) {
      const radius = spec.restricted_radius_ft;
      arc(`${end}_restricted`, basket, radius, facing - quarter, facing + quarter);
    }
  }
  return lines;
}

/** Court feet to the coordinates of a drawing in feet, where y points down: far side at the top. */
export function courtToSvg(x: number, y: number): Point {
  return [x, 0 - y]; // not -y, which makes a -0 of 0
}

/** Floor around the lines, so that a player who throws the ball in is still on the drawing. */
const MARGIN_FT = 4;

/** The part of the plane a court drawing shows, in the coordinates of courtToSvg. */
export function courtViewBox(spec: CourtSpec): { x: number; y: number; width: number; height: number } {
  const width = spec.length_ft + 2 * MARGIN_FT;
  const height = spec.width_ft + 2 * MARGIN_FT;
  return { x: -width / 2, y: -height / 2, width, height };
}

/** Every painted line as an SVG path, in the coordinates of courtToSvg. */
export function courtPaths(spec: CourtSpec): { name: string; d: string }[] {
  const at = (x: number, y: number) =>
    courtToSvg(x, y)
      .map((value) => Number(value.toFixed(4)))
      .join(" ");
  return courtLines(spec).map((line) => {
    if (line.kind === "segment") {
      return { name: line.name, d: `M${at(...line.p0)}L${at(...line.p1)}` };
    }
    const { center, radius, theta0, theta1 } = line;
    const on = (theta: number) =>
      at(center[0] + radius * Math.cos(theta), center[1] + radius * Math.sin(theta));
    // In two halves, because one SVG arc can't go all the way around.
    const half = (to: number) => `A${radius} ${radius} 0 0 0 ${on(to)}`;
    return { name: line.name, d: `M${on(theta0)}${half((theta0 + theta1) / 2)}${half(theta1)}` };
  });
}
