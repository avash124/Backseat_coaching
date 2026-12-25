import { describe, expect, it, vi } from "vitest";

import sample from "@/lib/fixtures/overlay-phase2-3s.json";
import {
  OverlayFormatError,
  contentRect,
  fetchOverlay,
  findFrame,
  frameBoxes,
  parseOverlay,
  scaleBox,
  trackColor,
} from "@/lib/overlay";

// The fixture is the first 3 s of backend/tracking/runs/phase2-final/tracks.json
// converted to overlay-1: 1920x1080 at 30 fps, 90 frames, all tracks players,
// track 8 interpolated (observed=0) over frames 60-66.

function overlayFile(overrides: Record<string, unknown> = {}) {
  return {
    schema_version: "overlay-1",
    video: { width: 100, height: 50, fps: 10 },
    tracks: { "1": { role: "player" }, "2": { role: "referee" }, "3": { role: "unknown" } },
    t: [0, 0.1, 0.2],
    boxes: [
      [[1, 0, 0, 10, 20, 1], [2, 50, 0, 60, 20, 1], [3, 70, 0, 80, 20, 1]],
      [],
      [[1, 2, 0, 12, 20, 0]],
    ],
    ...overrides,
  };
}

describe("parseOverlay", () => {
  it("flattens the fixture", () => {
    const overlay = parseOverlay(sample);
    expect(overlay.width).toBe(1920);
    expect(overlay.height).toBe(1080);
    expect(overlay.t).toHaveLength(90);
    expect(overlay.frameInterval).toBeCloseTo(1 / 30, 9);
    expect(overlay.frameStart).toHaveLength(91);
    expect(overlay.boxes).toHaveLength(overlay.frameStart[90] * 6);
    expect(overlay.roles.get(0)).toBe("player");
    expect(frameBoxes(overlay, 0, false)[0]).toEqual({
      trackId: 0,
      role: "player",
      x1: 1199,
      y1: 561,
      x2: 1338,
      y2: 717,
      observed: true,
    });
  });

  it("keeps interpolated boxes, marked as not observed", () => {
    const overlay = parseOverlay(sample);
    const filled = frameBoxes(overlay, 60, false).filter((box) => !box.observed);
    expect(filled.map((box) => box.trackId)).toEqual([8]);
    expect(frameBoxes(overlay, 59, false).every((box) => box.observed)).toBe(true);
  });

  it("handles frames with no boxes", () => {
    const overlay = parseOverlay(overlayFile());
    expect(frameBoxes(overlay, 1, true)).toEqual([]);
    expect(frameBoxes(overlay, 2, true)).toHaveLength(1);
    expect(frameBoxes(overlay, -1, true)).toEqual([]);
    expect(frameBoxes(overlay, 3, true)).toEqual([]);
  });

  it("uses the median timestamp step, so a tracker stride keeps boxes on every frame", () => {
    // Every other frame of a 30 fps video.
    const overlay = parseOverlay(overlayFile({ video: { width: 100, height: 50, fps: 30 }, t: [0, 1 / 15, 2 / 15] }));
    expect(overlay.frameInterval).toBeCloseTo(1 / 15, 9);
    expect(findFrame(overlay.t, 1 / 30, overlay.frameInterval)).toBe(0);
  });

  it("falls back to 1/fps with a single frame", () => {
    const overlay = parseOverlay(overlayFile({ t: [0], boxes: [[]] }));
    expect(overlay.frameInterval).toBeCloseTo(0.1, 9);
  });

  it.each([
    ["a different schema version", { schema_version: "overlay-2" }],
    ["a tracks.json instead", { schema_version: "1.1" }],
    ["no video size", { video: { width: 0, height: 50, fps: 10 } }],
    ["no fps", { video: { width: 100, height: 50 } }],
    ["an unknown role", { tracks: { "1": { role: "coach" } } }],
    ["a non-numeric track id", { tracks: { abc: { role: "player" } } }],
    ["t and boxes of different lengths", { t: [0, 0.1] }],
    ["timestamps out of order", { t: [0, 0.2, 0.1] }],
    ["a repeated timestamp", { t: [0, 0.1, 0.1] }],
    ["a short box", { boxes: [[[1, 0, 0, 10]], [], []] }],
    ["a non-numeric coordinate", { boxes: [[[1, 0, "0", 10, 20, 1]], [], []] }],
    ["a frame that is not a list", { boxes: [{}, [], []] }],
  ])("rejects %s", (_, overrides) => {
    expect(() => parseOverlay(overlayFile(overrides))).toThrow(OverlayFormatError);
  });

  it.each([null, [], "overlay-1", 3])("rejects %j as a whole file", (value) => {
    expect(() => parseOverlay(value)).toThrow(OverlayFormatError);
  });
});

describe("findFrame", () => {
  it.each([25, 30, 50, 59.94, 60, 120])("finds boxes for every picture of a %d fps film", (fps) => {
    // As tracking/remote/job.py writes it: every second frame above 45 fps, times in whole ms.
    const stride = fps > 45 ? 2 : 1;
    const t = Array.from({ length: 600 }, (_, i) => Math.round((i * stride * 1000) / fps) / 1000);
    const { frameInterval } = parseOverlay(overlayFile({ t, boxes: t.map(() => []) }));

    const pictures = Array.from({ length: 599 * stride + 1 }, (_, n) => n / fps);
    expect(pictures.filter((time) => findFrame(t, time, frameInterval) < 0)).toEqual([]);
  });

  const t = new Float64Array([0, 1 / 30, 2 / 30, 3 / 30, 0.5]); // a gap after frame 3
  const interval = 1 / 30;

  it("finds exact frame times", () => {
    expect(findFrame(t, 0, interval)).toBe(0);
    expect(findFrame(t, 2 / 30, interval)).toBe(2);
    expect(findFrame(t, 0.5, interval)).toBe(4);
  });

  it("takes the nearest frame within half an interval", () => {
    expect(findFrame(t, 1 / 30 + 0.01, interval)).toBe(1);
    expect(findFrame(t, 2 / 30 - 0.01, interval)).toBe(2);
    expect(findFrame(t, 0.5 + 0.016, interval)).toBe(4);
  });

  it("draws nothing before the first frame, after the last, or inside a gap", () => {
    expect(findFrame(t, -0.02, interval)).toBe(-1);
    expect(findFrame(t, 0.52, interval)).toBe(-1);
    expect(findFrame(t, 0.3, interval)).toBe(-1);
  });

  it("copes with no frames and a missing time", () => {
    expect(findFrame(new Float64Array(), 0, interval)).toBe(-1);
    expect(findFrame(t, Number.NaN, interval)).toBe(-1);
  });

  it("matches every frame of the fixture at its own timestamp and midway to the next", () => {
    const overlay = parseOverlay(sample);
    for (let i = 0; i < overlay.t.length; i++) {
      expect(findFrame(overlay.t, overlay.t[i], overlay.frameInterval)).toBe(i);
      expect(findFrame(overlay.t, overlay.t[i] + overlay.frameInterval * 0.49, overlay.frameInterval)).toBe(i);
    }
  });
});

describe("contentRect", () => {
  it("fills an element of the same shape", () => {
    expect(contentRect(640, 360, 1920, 1080)).toEqual({ x: 0, y: 0, width: 640, height: 360 });
  });

  it("pillarboxes a 4:3 video in a 16:9 element", () => {
    expect(contentRect(640, 360, 640, 480)).toEqual({ x: 80, y: 0, width: 480, height: 360 });
  });

  it("letterboxes a wide video in a taller element", () => {
    expect(contentRect(400, 400, 1920, 1080)).toEqual({ x: 0, y: 87.5, width: 400, height: 225 });
  });

  it("is null until the video and element have a size", () => {
    expect(contentRect(640, 360, 0, 0)).toBeNull();
    expect(contentRect(0, 0, 1920, 1080)).toBeNull();
  });
});

describe("scaleBox", () => {
  it("scales source pixels into the displayed picture", () => {
    const rect = contentRect(640, 360, 1920, 1080)!;
    expect(scaleBox(rect, 1920, 1080, 960, 540, 1920, 1080)).toEqual({ x: 320, y: 180, width: 320, height: 180 });
  });

  it("offsets by the pillarbox bars", () => {
    const rect = contentRect(640, 360, 640, 480)!;
    expect(scaleBox(rect, 640, 480, 0, 0, 640, 480)).toEqual({ x: 80, y: 0, width: 480, height: 360 });
  });

  it("uses the overlay's own size when the served video is a different resolution", () => {
    // Boxes measured on 1920x1080, video served at 1280x720.
    const rect = contentRect(1280, 720, 1280, 720)!;
    expect(scaleBox(rect, 1920, 1080, 960, 540, 1920, 1080)).toEqual({ x: 640, y: 360, width: 640, height: 360 });
  });
});

describe("frameBoxes", () => {
  const overlay = parseOverlay(overlayFile());

  it("hides referees and unknown roles unless asked", () => {
    expect(frameBoxes(overlay, 0, false).map((box) => box.trackId)).toEqual([1]);
    expect(frameBoxes(overlay, 0, true).map((box) => [box.trackId, box.role])).toEqual([
      [1, "player"],
      [2, "referee"],
      [3, "unknown"],
    ]);
  });

  it("treats a track missing from the track list as unknown", () => {
    const missing = parseOverlay(overlayFile({ tracks: {} }));
    expect(frameBoxes(missing, 0, false)).toEqual([]);
    expect(frameBoxes(missing, 0, true).every((box) => box.role === "unknown")).toBe(true);
  });
});

describe("trackColor", () => {
  it("is stable and differs between neighbouring tracks", () => {
    expect(trackColor(7)).toBe(trackColor(7));
    const colors = new Set(Array.from({ length: 12 }, (_, id) => trackColor(id)));
    expect(colors.size).toBe(12);
  });
});

function streamed(text: string, chunkSize: number, init: ResponseInit = {}) {
  const bytes = new TextEncoder().encode(text);
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      for (let i = 0; i < bytes.length; i += chunkSize) controller.enqueue(bytes.slice(i, i + chunkSize));
      controller.close();
    },
  });
  return new Response(body, init);
}

describe("fetchOverlay", () => {
  it("reports bytes as they arrive and parses the result", async () => {
    // Small chunks split multi-byte characters; the decoder must stitch them.
    const text = JSON.stringify({ ...overlayFile(), note: "café ✓" });
    const progress: number[] = [];
    const fetchImpl = vi.fn(async () => streamed(text, 7));

    const overlay = await fetchOverlay("https://s3.test/overlay.json", (bytes) => progress.push(bytes), fetchImpl);

    expect(fetchImpl).toHaveBeenCalledWith("https://s3.test/overlay.json");
    expect(overlay.t).toHaveLength(3);
    expect(progress.at(-1)).toBe(new TextEncoder().encode(text).length);
    expect(progress).toEqual([...progress].sort((a, b) => a - b));
  });

  it("fails on an HTTP error, such as an expired link", async () => {
    const fetchImpl = vi.fn(async () => new Response("denied", { status: 403 }));
    await expect(fetchOverlay("u", () => {}, fetchImpl)).rejects.toThrow("403");
  });

  it("fails on a body that is not JSON", async () => {
    const fetchImpl = vi.fn(async () => streamed("<Error>NoSuchKey</Error>", 8));
    await expect(fetchOverlay("u", () => {}, fetchImpl)).rejects.toThrow(OverlayFormatError);
  });

  it("fails on the wrong schema", async () => {
    const fetchImpl = vi.fn(async () => streamed(JSON.stringify(overlayFile({ schema_version: "0" })), 64));
    await expect(fetchOverlay("u", () => {}, fetchImpl)).rejects.toThrow(OverlayFormatError);
  });
});
