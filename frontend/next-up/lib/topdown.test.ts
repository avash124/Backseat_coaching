import { describe, expect, it, vi } from "vitest";

import { courtSpec } from "@/lib/court";
// 20 s of a made-up play from backend/tracking/topdown.py: no court from 12.0 to 13.5 s, track 13
// unseen from 8.5 to 10.3 s, track 14 guessed from 6.0 to 6.5 s, referees 21 and 22, 23 unknown.
import sample from "@/lib/fixtures/topdown-hs-20s.json";
import {
  TopdownFormatError,
  fetchTopdown,
  parseTopdown,
  positionsAt,
  topdownTransfer,
} from "@/lib/topdown";

const COURT = { ...courtSpec("hs", 85.75), length_source: "measured" };

function topdownFile(overrides: Record<string, unknown> = {}) {
  return {
    schema_version: "topdown-1",
    court: COURT,
    tracks: { "1": { role: "player" }, "2": { role: "referee" }, "3": { role: "unknown" } },
    t: [0, 0.1, 0.2],
    mapped: [1, 1, 1],
    gaps: [],
    dots: [
      [[1, 0, -100, 1], [2, 50, 0, 1], [3, 70, 0, 1]],
      [[1, 10, -80, 0]],
      [[1, 20, -60, 1]],
    ],
    ...overrides,
  };
}

describe("parseTopdown", () => {
  it("flattens the sample", () => {
    const topdown = parseTopdown(sample);
    expect(topdown.court).toEqual(courtSpec("hs", 85.75));
    expect(topdown.lengthSource).toBe("measured");
    expect(topdown.t).toHaveLength(200);
    expect(topdown.stepInterval).toBeCloseTo(0.1, 6);
    expect(topdown.dots).toHaveLength(topdown.stepStart[200] * 4);
    expect(topdown.roles.get(21)).toBe("referee");
    expect(topdown.gaps).toEqual([{ start_s: 12, end_s: 13.5, reason: "no_court_in_view" }]);
  });

  it("accepts a film without a single step", () => {
    const empty = parseTopdown(topdownFile({ t: [], mapped: [], dots: [] }));
    expect(positionsAt(empty, 0, true)).toEqual({ dots: null, missing: "none" });
  });

  it.each([
    ["a different schema version", { schema_version: "topdown-2" }],
    ["no court", { court: undefined }],
    ["an unknown level", { court: { ...COURT, level: "fiba" } }],
    ["a court without a length", { court: { ...COURT, length_ft: undefined } }],
    ["a court without a source for its length", { court: { ...COURT, length_source: "guessed" } }],
    ["an unknown role", { tracks: { "1": { role: "coach" } } }],
    ["a non-numeric track id", { tracks: { abc: { role: "player" } } }],
    ["lists of different lengths", { mapped: [1, 1] }],
    ["timestamps out of order", { t: [0, 0.2, 0.1] }],
    ["a timestamp that is no number", { t: [0, null, 0.2] }],
    ["a mapped flag other than 0 and 1", { mapped: [1, true, 1] }],
    ["a step that is not a list", { dots: [{}, [], []] }],
    ["a short dot", { dots: [[[1, 0, 0]], [], []] }],
    ["a position in fractions", { dots: [[[1, 0.5, 0, 1]], [], []] }],
    ["an unknown reason for a gap", { gaps: [[0, 1, "lunch"]] }],
    ["no gaps list", { gaps: undefined }],
  ])("rejects %s", (_, overrides) => {
    expect(() => parseTopdown(topdownFile(overrides))).toThrow(TopdownFormatError);
  });
});

describe("positionsAt", () => {
  const topdown = parseTopdown(topdownFile());
  const player = (file: Record<string, unknown>, time: number) =>
    positionsAt(parseTopdown(topdownFile(file)), time, false).dots?.map(({ x, y }) => [x, y]);

  it("gives feet at a step, and whether the position was measured", () => {
    expect(positionsAt(topdown, 0, false)).toEqual({
      dots: [{ trackId: 1, role: "player", x: 0, y: -10, observed: true }],
      missing: null,
    });
    expect(positionsAt(topdown, 0.1, false).dots![0].observed).toBe(false);
  });

  it.each([
    [0.025, 0.25, -9.5],
    [0.05, 0.5, -9],
    [0.075, 0.75, -8.5],
    [0.18, 1.8, -6.4],
  ])("moves evenly between the steps (%d s)", (time, x, y) => {
    const [dot] = positionsAt(topdown, time, false).dots!;
    expect(dot.x).toBeCloseTo(x, 9);
    expect(dot.y).toBeCloseTo(y, 9);
  });

  it("shows referees and others only when asked", () => {
    expect(positionsAt(topdown, 0, false).dots!.map((d) => d.trackId)).toEqual([1]);
    expect(positionsAt(topdown, 0, true).dots!.map((d) => d.role)).toEqual([
      "player",
      "referee",
      "unknown",
    ]);
  });

  it("doesn't move a track toward a step it is missing in", () => {
    const at = (time: number) => positionsAt(topdown, time, true).dots!.map((d) => [d.trackId, Math.round(d.x * 10)]);
    expect(at(0.04)).toEqual([[1, 4], [2, 50], [3, 70]]);
    expect(at(0.06).map(([id]) => id)).toEqual([1]);
  });

  it("neither moves toward a gap nor across one", () => {
    const gap = { mapped: [1, 0, 1], gaps: [[0.08, 0.12, "drifted"]] };
    const far = [[[1, 0, 0, 1]], [], [[1, 900, 0, 1]]];
    expect(player({ ...gap, dots: far }, 0.04)).toEqual([[0, 0]]);
    expect(player({ ...gap, dots: far }, 0.16)).toEqual([[90, 0]]);
    expect(positionsAt(parseTopdown(topdownFile({ ...gap, dots: far })), 0.1, true)).toEqual({
      dots: null,
      missing: "drifted",
    });
  });

  it("knows the reason as far out as the steps next to a gap reach", () => {
    // A lost frame at 0.051 s makes the step at 0.1 s unmapped, which counts until 0.15 s.
    const file = { mapped: [1, 0, 1], gaps: [[0.051, 0.051, "drifted"]], dots: [[], [], []] };
    const topdown = parseTopdown(topdownFile(file));
    for (const time of [0.052, 0.1, 0.149]) {
      expect(positionsAt(topdown, time, true).missing).toBe("drifted");
    }
    expect(positionsAt(topdown, 0.16, true).missing).toBeNull();
  });

  it("doesn't bridge steps that the file leaves out", () => {
    const holes = { t: [0, 0.1, 0.9] };
    expect(player(holes, 0.14)).toEqual([[1, -8]]);
    expect(player(holes, 0.5)).toBeUndefined();
    expect(player(holes, 0.88)).toEqual([[2, -6]]);
  });

  it("shows the first and last step on the pictures just outside them", () => {
    // Real films: the first step at 0.1 s with the first picture at 0.033 s, the last step at
    // 60.0 s with the last picture at 60.093 s.
    expect(player({ t: [0.1, 0.2, 0.3] }, 0.033)).toEqual([[0, -10]]);
    expect(player({ t: [59.8, 59.9, 60] }, 60.093)).toEqual([[2, -6]]);
  });

  it("has nothing well before the first step, after the last, or without a time", () => {
    for (const time of [4.85, 5.35, Number.NaN]) {
      const file = parseTopdown(topdownFile({ t: [5, 5.1, 5.2] }));
      expect(positionsAt(file, time, true)).toEqual({ dots: null, missing: "none" });
    }
  });

  it("follows the sample through its gap and its missing track", () => {
    const file = parseTopdown(sample);
    const ids = (time: number) => positionsAt(file, time, false).dots?.map((d) => d.trackId);
    expect(positionsAt(file, 12.7, true)).toEqual({ dots: null, missing: "no_court_in_view" });
    expect(ids(11.8)).toContain(13);
    expect(ids(9.4)).not.toContain(13);
    expect(ids(9.4)).toHaveLength(9);
    const guessed = positionsAt(file, 6.25, false).dots!.filter((d) => !d.observed);
    expect(guessed.map((d) => d.trackId)).toEqual([14]);
    // Nobody jumps from one picture of a 60 fps film to the next: 0.6 ft is 36 ft/s.
    for (let frame = 0; frame < 19.8 * 60; frame++) {
      const now = positionsAt(file, frame / 60, true).dots ?? [];
      const next = positionsAt(file, (frame + 1) / 60, true).dots ?? [];
      for (const dot of now) {
        const later = next.find((d) => d.trackId === dot.trackId);
        if (later) expect(Math.hypot(later.x - dot.x, later.y - dot.y)).toBeLessThan(0.6);
      }
    }
  });
});

describe("fetchTopdown", () => {
  it("downloads, parses and hands over every buffer", async () => {
    const fetchImpl = vi.fn(async () => Response.json(topdownFile()));
    const topdown = await fetchTopdown("https://s3.test/topdown.json", fetchImpl);
    expect(fetchImpl).toHaveBeenCalledWith("https://s3.test/topdown.json");
    const moved = structuredClone(topdown, { transfer: topdownTransfer(topdown) });
    expect(topdown.dots).toHaveLength(0); // moved, not copied
    expect(positionsAt(moved, 0, true).dots).toHaveLength(3);
  });

  it("fails on an HTTP error, such as an expired link", async () => {
    const fetchImpl = vi.fn(async () => new Response("denied", { status: 403 }));
    await expect(fetchTopdown("u", fetchImpl)).rejects.toThrow("403");
  });
});
