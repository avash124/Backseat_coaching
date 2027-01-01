/**
 * Where everybody stands on the court: the "topdown-1" file the backend publishes
 * (backend/tracking/topdown.py), and finding the positions at any moment of the film.
 *
 * topdown-1 (served gzip-encoded; the browser inflates it):
 *   { schema_version: "topdown-1",
 *     court: CourtSpec plus length_source,
 *     tracks: { "<track_id>": { role } },        // the same ids as in overlay-1
 *     t: [seconds per step, ascending, on the clock of video.currentTime],   // 10 steps a second
 *     mapped: [1 | 0 per step],                  // 0: where the camera looks is not known
 *     gaps: [[start_s, end_s, reason], ...],     // the stretches that are not mapped
 *     dots: [per step: [[track_id, x, y, observed (1|0)], ...]] }      // tenths of a foot
 *
 * Only types are imported, so the worker bundle stays small.
 */

import type { CourtGap, CourtLevel } from "@/lib/api";
import type { CourtSpec } from "@/lib/court";
import type { Role } from "@/lib/overlay";

export const TOPDOWN_SCHEMA_VERSION = "topdown-1";

const ROLES: readonly unknown[] = ["player", "referee", "unknown"] satisfies Role[];
const LEVELS: readonly unknown[] = ["hs", "ncaa", "nba"] satisfies CourtLevel[];
const REASONS: readonly unknown[] = [
  "no_court_in_view",
  "drifted",
  "other_view",
] satisfies CourtGap["reason"][];

export type LengthSource = "measured" | "standard" | "given";
const LENGTH_SOURCES: readonly unknown[] = [
  "measured",
  "standard",
  "given",
] satisfies LengthSource[];

/** Numbers per dot in Topdown.dots: track_id, x, y (tenths of a foot), observed. */
export const DOT_FIELDS = 4;

/** topdown-1 flattened into typed arrays: 16 bytes a dot, and transferable from a worker. */
export interface Topdown {
  court: CourtSpec;
  lengthSource: LengthSource;
  roles: Map<number, Role>;
  /** Seconds between steps. */
  stepInterval: number;
  /** Time of each step, strictly ascending. */
  t: Float64Array;
  mapped: Uint8Array;
  gaps: CourtGap[];
  /** The dots of step i are dot numbers stepStart[i] up to (not including) stepStart[i + 1]. */
  stepStart: Uint32Array;
  /** DOT_FIELDS numbers per dot. */
  dots: Int32Array;
}

export class TopdownFormatError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "TopdownFormatError";
  }
}

function fail(message: string): never {
  throw new TopdownFormatError(message);
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function parseCourt(court: unknown): { court: CourtSpec; lengthSource: LengthSource } {
  if (!isRecord(court)) fail("Topdown has no court");
  if (!LEVELS.includes(court.level)) fail("Unknown court level");
  if (!LENGTH_SOURCES.includes(court.length_source)) fail("Unknown court length_source");
  const feet = (key: keyof CourtSpec): number => {
    const value = court[key];
    if (typeof value !== "number" || !(value > 0 && value < 200)) fail(`Bad court ${key}`);
    return value;
  };
  return {
    court: {
      level: court.level as CourtLevel,
      length_ft: feet("length_ft"),
      width_ft: feet("width_ft"),
      lane_width_ft: feet("lane_width_ft"),
      three_radius_ft: feet("three_radius_ft"),
      three_corner_ft: feet("three_corner_ft"),
      ft_line_from_baseline_ft: feet("ft_line_from_baseline_ft"),
      basket_from_baseline_ft: feet("basket_from_baseline_ft"),
      circle_radius_ft: feet("circle_radius_ft"),
      restricted_radius_ft:
        court.restricted_radius_ft === null ? null : feet("restricted_radius_ft"),
    },
    lengthSource: court.length_source as LengthSource,
  };
}

/** Validate parsed topdown-1 JSON and flatten it. Throws TopdownFormatError on anything off-contract. */
export function parseTopdown(data: unknown): Topdown {
  if (!isRecord(data)) fail("Topdown is not a JSON object");
  if (data.schema_version !== TOPDOWN_SCHEMA_VERSION) {
    fail(`Unsupported topdown schema_version ${JSON.stringify(data.schema_version)}`);
  }
  const { court, lengthSource } = parseCourt(data.court);

  if (!isRecord(data.tracks)) fail("Topdown tracks must be an object");
  const roles = new Map<number, Role>();
  for (const [key, info] of Object.entries(data.tracks)) {
    const id = Number(key);
    if (!Number.isInteger(id) || id < 0) fail(`Bad track id ${JSON.stringify(key)}`);
    if (!isRecord(info) || !ROLES.includes(info.role)) fail(`Track ${key} has no valid role`);
    roles.set(id, info.role as Role);
  }

  const { t: times, mapped: flags, dots: steps, gaps: stretches } = data;
  if (!Array.isArray(times) || !Array.isArray(flags) || !Array.isArray(steps)) {
    fail("Topdown needs t, mapped and dots arrays");
  }
  if (times.length !== flags.length || times.length !== steps.length) {
    fail("Topdown t, mapped and dots differ in length");
  }

  const t = new Float64Array(times.length);
  const mapped = new Uint8Array(times.length);
  const stepStart = new Uint32Array(times.length + 1);
  let stepInterval = Infinity;
  let count = 0;
  for (let i = 0; i < times.length; i++) {
    if (typeof times[i] !== "number") fail(`Bad timestamp at step ${i}`);
    if (i > 0 && !(times[i] > t[i - 1])) fail(`Timestamps must increase (step ${i})`);
    if (flags[i] !== 0 && flags[i] !== 1) fail(`Bad mapped flag at step ${i}`);
    if (!Array.isArray(steps[i])) fail(`Dots of step ${i} must be an array`);
    if (i > 0) stepInterval = Math.min(stepInterval, times[i] - t[i - 1]);
    t[i] = times[i];
    mapped[i] = flags[i];
    stepStart[i] = count;
    count += steps[i].length;
  }
  stepStart[times.length] = count;

  const dots = new Int32Array(count * DOT_FIELDS);
  let offset = 0;
  for (let i = 0; i < steps.length; i++) {
    for (const dot of steps[i] as unknown[]) {
      if (!Array.isArray(dot) || dot.length !== DOT_FIELDS) fail(`Bad dot in step ${i}`);
      for (let k = 0; k < DOT_FIELDS; k++) {
        if (!Number.isInteger(dot[k])) fail(`Bad dot in step ${i}`);
        dots[offset++] = dot[k];
      }
    }
  }

  if (!Array.isArray(stretches)) fail("Topdown gaps must be an array");
  const gaps = stretches.map((gap: unknown): CourtGap => {
    if (!Array.isArray(gap) || gap.length !== 3) fail("Bad gap");
    const [start_s, end_s, reason] = gap;
    if (typeof start_s !== "number" || typeof end_s !== "number" || !REASONS.includes(reason)) {
      fail("Bad gap");
    }
    return { start_s, end_s, reason };
  });

  return {
    court,
    lengthSource,
    roles,
    stepInterval: Number.isFinite(stepInterval) ? stepInterval : 0.1,
    t,
    mapped,
    gaps,
    stepStart,
    dots,
  };
}

/** What topdown.worker.ts posts back to the page. */
export type TopdownWorkerMessage =
  | { type: "done"; topdown: Topdown }
  | { type: "error"; message: string };

/** The buffers to hand to postMessage so the positions move to the page without a copy. */
export function topdownTransfer({ t, mapped, stepStart, dots }: Topdown): ArrayBuffer[] {
  return [t.buffer, mapped.buffer, stepStart.buffer, dots.buffer] as ArrayBuffer[];
}

export async function fetchTopdown(url: string, fetchImpl: typeof fetch = fetch): Promise<Topdown> {
  const response = await fetchImpl(url);
  if (!response.ok) throw new Error(`Topdown request failed (${response.status})`);
  return parseTopdown(await response.json());
}

export interface Dot {
  trackId: number;
  role: Role;
  /** Court feet, see lib/court.ts. */
  x: number;
  y: number;
  /** False for a position filled in between sightings rather than measured. */
  observed: boolean;
}

/** Either the dots at one moment, or why there are none ("none": the file says nothing about it). */
export type Positions =
  | { dots: Dot[]; missing: null }
  | { dots: null; missing: CourtGap["reason"] | "none" };

/** The last step at or before `time`, or -1. */
function lastStep(t: ArrayLike<number>, time: number): number {
  let lo = 0;
  let hi = t.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (t[mid] <= time) lo = mid + 1;
    else hi = mid;
  }
  return lo - 1;
}

function missingAt(topdown: Topdown, time: number): Positions {
  // The unmapped step nearest to a gap can lie half a step outside it, and `time` half a step
  // further out.
  const slack = topdown.stepInterval + 0.001;
  const gap = topdown.gaps.find((g) => time >= g.start_s - slack && time <= g.end_s + slack);
  return { dots: null, missing: gap?.reason ?? "none" };
}

/**
 * Where everybody is at `time`. Between two steps the positions are interpolated, but never into
 * or across a gap in the mapping, nor for a track that is missing in one of the steps: those show
 * up to half a step away from where they were last known. Referees and people of unknown role only
 * when asked for.
 */
export function positionsAt(topdown: Topdown, time: number, showReferees: boolean): Positions {
  const { t, mapped, stepInterval, stepStart, dots, roles } = topdown;
  const before = lastStep(t, time);
  const after = before + 1;
  const between = before >= 0 && after < t.length;
  const share = between ? (time - t[before]) / (t[after] - t[before]) : 0;

  // The step nearest in time decides whether there is a court, and who is on it.
  const nearest = before < 0 || share >= 0.5 ? after : before;
  // A film's first and last pictures can lie almost a step outside the steps, and a paused video
  // stands on them.
  const reach = between ? stepInterval / 2 : stepInterval;
  const near = Math.abs(t[nearest] - time) <= reach + 0.001; // t is in whole ms
  if (!near || !mapped[nearest]) return missingAt(topdown, time);

  const other = nearest === before ? after : before;
  const blend = between && t[after] - t[before] < stepInterval * 1.5; // a gap has no dots
  const weight = nearest === before ? share : 1 - share; // of the other step

  const result: Dot[] = [];
  for (let d = stepStart[nearest]; d < stepStart[nearest + 1]; d++) {
    const o = d * DOT_FIELDS;
    const trackId = dots[o];
    const role = roles.get(trackId) ?? "unknown";
    if (role !== "player" && !showReferees) continue;
    let x = dots[o + 1];
    let y = dots[o + 2];
    if (blend) {
      for (let e = stepStart[other]; e < stepStart[other + 1]; e++) {
        const p = e * DOT_FIELDS;
        if (dots[p] !== trackId) continue;
        x += (dots[p + 1] - x) * weight;
        y += (dots[p + 2] - y) * weight;
        break;
      }
    }
    result.push({ trackId, role, x: x / 10, y: y / 10, observed: dots[o + 3] !== 0 });
  }
  return { dots: result, missing: null };
}
