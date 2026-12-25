/**
 * The tracking overlay drawn over the results video: the "overlay-1" file the
 * backend publishes, and the pure math for drawing it in sync with playback.
 *
 * overlay-1 (served gzip-encoded; the browser inflates it):
 *   { schema_version: "overlay-1",
 *     video: { width, height, fps },            // source-video pixels / frame rate
 *     tracks: { "<track_id>": { role } },       // "player" | "referee" | "unknown"
 *     t: [seconds per tracked frame, ascending, on the clock of video.currentTime],
 *     boxes: [per frame: [[track_id, x1, y1, x2, y2, observed (1|0)], ...]] }
 *
 * No imports, so the worker bundle stays small and Node can run it directly.
 */

export const OVERLAY_SCHEMA_VERSION = "overlay-1";

export type Role = "player" | "referee" | "unknown";
const ROLES: readonly string[] = ["player", "referee", "unknown"];

/** Numbers per box in Overlay.boxes: track_id, x1, y1, x2, y2, observed. */
export const BOX_FIELDS = 6;

/** overlay-1 flattened into typed arrays: ~24 bytes a box, and transferable from a worker. */
export interface Overlay {
  /** Size of the source video the boxes were measured in. */
  width: number;
  height: number;
  /** Seconds between tracked frames: the median step of t, so a tracker stride is accounted for. */
  frameInterval: number;
  roles: Map<number, Role>;
  /** Timestamp of each tracked frame, strictly ascending. */
  t: Float64Array;
  /** The boxes of frame i are box numbers frameStart[i] up to (not including) frameStart[i + 1]. */
  frameStart: Uint32Array;
  /** BOX_FIELDS numbers per box. */
  boxes: Float32Array;
}

export class OverlayFormatError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "OverlayFormatError";
  }
}

function fail(message: string): never {
  throw new OverlayFormatError(message);
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isPositive(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value) && value > 0;
}

/** Validate parsed overlay-1 JSON and flatten it. Throws OverlayFormatError on anything off-contract. */
export function parseOverlay(data: unknown): Overlay {
  if (!isRecord(data)) fail("Overlay is not a JSON object");
  if (data.schema_version !== OVERLAY_SCHEMA_VERSION) {
    fail(`Unsupported overlay schema_version ${JSON.stringify(data.schema_version)}`);
  }

  const video = data.video;
  if (!isRecord(video) || !isPositive(video.width) || !isPositive(video.height) || !isPositive(video.fps)) {
    fail("Overlay video needs a positive width, height and fps");
  }

  if (!isRecord(data.tracks)) fail("Overlay tracks must be an object");
  const roles = new Map<number, Role>();
  for (const [key, info] of Object.entries(data.tracks)) {
    const id = Number(key);
    if (!Number.isInteger(id) || id < 0) fail(`Bad track id ${JSON.stringify(key)}`);
    if (!isRecord(info) || typeof info.role !== "string" || !ROLES.includes(info.role)) {
      fail(`Track ${key} has no valid role`);
    }
    roles.set(id, info.role as Role);
  }

  const times = data.t;
  const frames = data.boxes;
  if (!Array.isArray(times) || !Array.isArray(frames)) fail("Overlay needs t and boxes arrays");
  if (times.length !== frames.length) fail("Overlay t and boxes differ in length");

  const t = new Float64Array(times.length);
  const frameStart = new Uint32Array(times.length + 1);
  let count = 0;
  for (let i = 0; i < times.length; i++) {
    const time = times[i];
    if (typeof time !== "number" || !Number.isFinite(time)) fail(`Bad timestamp at frame ${i}`);
    if (i > 0 && time <= t[i - 1]) fail(`Timestamps must increase (frame ${i})`);
    t[i] = time;
    const frame = frames[i];
    if (!Array.isArray(frame)) fail(`Frame ${i} boxes must be an array`);
    frameStart[i] = count;
    count += frame.length;
  }
  frameStart[times.length] = count;

  const boxes = new Float32Array(count * BOX_FIELDS);
  let offset = 0;
  for (let i = 0; i < frames.length; i++) {
    for (const box of frames[i] as unknown[]) {
      if (!Array.isArray(box) || box.length !== BOX_FIELDS) fail(`Bad box in frame ${i}`);
      for (let k = 0; k < BOX_FIELDS; k++) {
        const value = box[k];
        if (typeof value !== "number" || !Number.isFinite(value)) fail(`Bad box in frame ${i}`);
        boxes[offset++] = value;
      }
    }
  }

  return {
    width: video.width,
    height: video.height,
    frameInterval: medianStep(t) ?? 1 / video.fps,
    roles,
    t,
    frameStart,
    boxes,
  };
}

function medianStep(t: Float64Array): number | null {
  if (t.length < 2) return null;
  const steps = new Float64Array(t.length - 1);
  for (let i = 1; i < t.length; i++) steps[i - 1] = t[i] - t[i - 1];
  steps.sort();
  return steps[steps.length >> 1];
}

/** What overlay.worker.ts posts back to the page. */
export type OverlayWorkerMessage =
  | { type: "progress"; bytes: number }
  | { type: "done"; overlay: Overlay }
  | { type: "error"; message: string };

/** The buffers to hand to postMessage so the overlay moves to the page without a copy. */
export function overlayTransfer(overlay: Overlay): ArrayBuffer[] {
  return [overlay.t.buffer, overlay.frameStart.buffer, overlay.boxes.buffer] as ArrayBuffer[];
}

// The file's timestamps are rounded to the millisecond, so half a frame interval can come out
// almost 1 ms short. On 60 fps film only every other frame is tracked, which puts the frames in
// between exactly half an interval from their neighbours: without this, their boxes blink.
const SLACK_S = 0.001;

/**
 * The tracked frame nearest `time`, or -1 if none lies within half a frame
 * interval (before the first frame, after the last, or inside a gap).
 */
export function findFrame(t: ArrayLike<number>, time: number, frameInterval: number): number {
  const n = t.length;
  if (n === 0 || !Number.isFinite(time)) return -1;
  // First frame at or after `time`.
  let lo = 0;
  let hi = n - 1;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (t[mid] < time) lo = mid + 1;
    else hi = mid;
  }
  const nearest = lo > 0 && time - t[lo - 1] <= Math.abs(t[lo] - time) ? lo - 1 : lo;
  return Math.abs(t[nearest] - time) <= frameInterval / 2 + SLACK_S ? nearest : -1;
}

export interface Rect {
  x: number;
  y: number;
  width: number;
  height: number;
}

/**
 * Where the picture sits inside a video element with object-fit: contain:
 * scaled to fit, centered, with letterbox or pillarbox bars around it.
 * Null until both the element and the video have a size.
 */
export function contentRect(
  elementWidth: number,
  elementHeight: number,
  videoWidth: number,
  videoHeight: number,
): Rect | null {
  if (!(elementWidth > 0 && elementHeight > 0 && videoWidth > 0 && videoHeight > 0)) return null;
  const scale = Math.min(elementWidth / videoWidth, elementHeight / videoHeight);
  const width = videoWidth * scale;
  const height = videoHeight * scale;
  return { x: (elementWidth - width) / 2, y: (elementHeight - height) / 2, width, height };
}

/** Map a source-pixel box (x1, y1, x2, y2) into the displayed picture `rect`. */
export function scaleBox(
  rect: Rect,
  sourceWidth: number,
  sourceHeight: number,
  x1: number,
  y1: number,
  x2: number,
  y2: number,
): Rect {
  const sx = rect.width / sourceWidth;
  const sy = rect.height / sourceHeight;
  return { x: rect.x + x1 * sx, y: rect.y + y1 * sy, width: (x2 - x1) * sx, height: (y2 - y1) * sy };
}

export interface OverlayBox {
  trackId: number;
  role: Role;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  /** False for a box filled in between detections rather than measured. */
  observed: boolean;
}

/** The boxes to draw for one frame. Referee and unknown-role tracks only when asked for. */
export function frameBoxes(overlay: Overlay, frame: number, showReferees: boolean): OverlayBox[] {
  const result: OverlayBox[] = [];
  if (frame < 0 || frame >= overlay.t.length) return result;
  const { boxes } = overlay;
  for (let b = overlay.frameStart[frame]; b < overlay.frameStart[frame + 1]; b++) {
    const o = b * BOX_FIELDS;
    const trackId = boxes[o];
    const role = overlay.roles.get(trackId) ?? "unknown";
    if (role !== "player" && !showReferees) continue;
    result.push({
      trackId,
      role,
      x1: boxes[o + 1],
      y1: boxes[o + 2],
      x2: boxes[o + 3],
      y2: boxes[o + 4],
      observed: boxes[o + 5] !== 0,
    });
  }
  return result;
}

/** A stable, bright color per track: golden-angle hues keep neighbouring IDs apart. */
export function trackColor(trackId: number): string {
  const hue = Math.round((trackId * 137.508) % 360);
  return `hsl(${hue} 90% 60%)`;
}

/**
 * Download and parse an overlay, reporting decompressed bytes as they arrive.
 * Content-Length is the gzip size, so there is no reliable total to show.
 */
export async function fetchOverlay(
  url: string,
  onProgress: (bytes: number) => void,
  fetchImpl: typeof fetch = fetch,
): Promise<Overlay> {
  const response = await fetchImpl(url);
  if (!response.ok) throw new Error(`Overlay request failed (${response.status})`);
  if (!response.body) throw new OverlayFormatError("Overlay response was empty");

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  const parts: string[] = [];
  let bytes = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    bytes += value.byteLength;
    parts.push(decoder.decode(value, { stream: true }));
    onProgress(bytes);
  }
  parts.push(decoder.decode());

  let data: unknown;
  try {
    data = JSON.parse(parts.join(""));
  } catch {
    throw new OverlayFormatError("Overlay is not valid JSON");
  }
  return parseOverlay(data);
}
