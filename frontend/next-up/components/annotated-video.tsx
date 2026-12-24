"use client";

import { Loader2 } from "lucide-react";
import { useEffect, useRef, useState, type ReactNode, type RefObject } from "react";

import { formatBytes } from "@/lib/format";
import {
  contentRect,
  findFrame,
  frameBoxes,
  scaleBox,
  trackColor,
  type Overlay,
  type OverlayBox,
  type OverlayWorkerMessage,
  type Rect,
} from "@/lib/overlay";

type OverlayState =
  | { status: "loading"; bytes: number }
  | { status: "ready"; overlay: Overlay }
  | { status: "error" };

/** Fetch and parse the overlay in a worker, so a full game doesn't freeze the page. */
function useOverlay(url: string | null): OverlayState | null {
  const [state, setState] = useState<{ url: string; value: OverlayState } | null>(null);

  useEffect(() => {
    if (!url) return;
    const worker = new Worker(new URL("../lib/overlay.worker.ts", import.meta.url));
    worker.onmessage = (event: MessageEvent<OverlayWorkerMessage>) => {
      const message = event.data;
      if (message.type === "progress") {
        setState({ url, value: { status: "loading", bytes: message.bytes } });
        return;
      }
      worker.terminate();
      if (message.type === "done") {
        setState({ url, value: { status: "ready", overlay: message.overlay } });
      } else {
        console.warn("Tracking overlay failed to load:", message.message);
        setState({ url, value: { status: "error" } });
      }
    };
    worker.onerror = (event) => {
      console.warn("Tracking overlay worker failed:", event.message);
      worker.terminate();
      setState({ url, value: { status: "error" } });
    };
    worker.postMessage({ url });
    return () => worker.terminate();
  }, [url]);

  if (!url) return null;
  return state?.url === url ? state.value : { status: "loading", bytes: 0 };
}

interface DrawOptions {
  boxes: boolean;
  ids: boolean;
  referees: boolean;
}

const NEUTRAL = "rgb(226 232 240)";
const HALO = "rgb(0 0 0 / 0.55)";
const LABEL_FONT = "600 11px ui-sans-serif, system-ui, sans-serif";
const LABEL_HEIGHT = 15;

function drawBoxes(
  context: CanvasRenderingContext2D,
  overlay: Overlay,
  boxes: OverlayBox[],
  picture: Rect,
  showIds: boolean,
) {
  context.font = LABEL_FONT;
  context.textBaseline = "middle";
  for (const box of boxes) {
    const r = scaleBox(picture, overlay.width, overlay.height, box.x1, box.y1, box.x2, box.y2);
    const player = box.role === "player";
    const color = player ? trackColor(box.trackId) : NEUTRAL;
    const width = player ? 2 : 1.5;

    // Interpolated boxes are dashed and faded so measured ones stand out.
    context.globalAlpha = box.observed ? 1 : 0.6;
    context.setLineDash(box.observed ? [] : [5, 4]);
    context.lineWidth = width + 2;
    context.strokeStyle = HALO;
    context.strokeRect(r.x, r.y, r.width, r.height);
    context.lineWidth = width;
    context.strokeStyle = color;
    context.strokeRect(r.x, r.y, r.width, r.height);

    if (showIds) {
      const text = String(box.trackId);
      const labelWidth = context.measureText(text).width + 8;
      const left = r.x - width / 2;
      // Above the box, or tucked inside it when the box touches the top of the picture.
      const top = r.y - LABEL_HEIGHT >= picture.y ? r.y - LABEL_HEIGHT : r.y;
      context.setLineDash([]);
      context.fillStyle = color;
      context.fillRect(left, top, labelWidth, LABEL_HEIGHT);
      context.fillStyle = "black";
      context.fillText(text, left + 4, top + LABEL_HEIGHT / 2 + 0.5);
    }
  }
  context.globalAlpha = 1;
  context.setLineDash([]);
}

/** Keep the canvas drawn for whatever frame the video is showing. */
function useOverlayCanvas(
  videoRef: RefObject<HTMLVideoElement | null>,
  canvasRef: RefObject<HTMLCanvasElement | null>,
  overlay: Overlay | null,
  options: DrawOptions,
) {
  const { boxes: showBoxes, ids: showIds, referees: showReferees } = options;

  useEffect(() => {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    const context = canvas?.getContext("2d");
    if (!video || !canvas || !context || !overlay) return;

    const draw = (time: number) => {
      const ratio = window.devicePixelRatio || 1;
      const width = video.clientWidth;
      const height = video.clientHeight;
      const pixelWidth = Math.round(width * ratio);
      const pixelHeight = Math.round(height * ratio);
      if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
        canvas.width = pixelWidth;
        canvas.height = pixelHeight;
      }
      context.setTransform(1, 0, 0, 1, 0, 0);
      context.clearRect(0, 0, canvas.width, canvas.height);
      if (!showBoxes) return;

      const picture = contentRect(width, height, video.videoWidth, video.videoHeight);
      const frame = findFrame(overlay.t, time, overlay.frameInterval);
      if (!picture || frame < 0) return;
      context.setTransform(ratio, 0, 0, ratio, 0, 0);
      drawBoxes(context, overlay, frameBoxes(overlay, frame, showReferees), picture, showIds);
    };
    const redraw = () => draw(video.currentTime);

    // Frame-accurate where supported: the callback carries the presented frame's time.
    let stopLoop: () => void;
    if (typeof video.requestVideoFrameCallback === "function") {
      let handle = 0;
      const onFrame = (_now: number, metadata: VideoFrameCallbackMetadata) => {
        draw(metadata.mediaTime);
        handle = video.requestVideoFrameCallback(onFrame);
      };
      handle = video.requestVideoFrameCallback(onFrame);
      stopLoop = () => video.cancelVideoFrameCallback(handle);
    } else {
      let handle = 0;
      const tick = () => {
        redraw();
        handle = video.paused ? 0 : requestAnimationFrame(tick);
      };
      const start = () => {
        cancelAnimationFrame(handle);
        handle = requestAnimationFrame(tick);
      };
      video.addEventListener("play", start);
      if (!video.paused) start();
      stopLoop = () => {
        video.removeEventListener("play", start);
        cancelAnimationFrame(handle);
      };
    }

    const events = ["seeked", "pause", "loadedmetadata"] as const;
    for (const name of events) video.addEventListener(name, redraw);
    const resize = new ResizeObserver(redraw);
    resize.observe(video);
    redraw();

    return () => {
      stopLoop();
      for (const name of events) video.removeEventListener(name, redraw);
      resize.disconnect();
      context.setTransform(1, 0, 0, 1, 0, 0);
      context.clearRect(0, 0, canvas.width, canvas.height);
    };
  }, [videoRef, canvasRef, overlay, showBoxes, showIds, showReferees]);
}

function Toggle({
  checked,
  onChange,
  disabled,
  children,
}: {
  checked: boolean;
  onChange: (checked: boolean) => void;
  disabled?: boolean;
  children: ReactNode;
}) {
  return (
    <label className="flex cursor-pointer items-center gap-2 text-sm has-disabled:cursor-not-allowed has-disabled:opacity-50">
      <input
        type="checkbox"
        className="size-4 accent-primary"
        checked={checked}
        disabled={disabled}
        onChange={(event) => onChange(event.target.checked)}
      />
      {children}
    </label>
  );
}

/**
 * The game video with player-tracking boxes drawn over it, in sync with
 * playback. The video plays normally whether or not the boxes load.
 */
export function AnnotatedVideo({
  src,
  overlayUrl,
  videoRef,
  analyzing,
}: {
  src: string;
  overlayUrl: string | null;
  videoRef: RefObject<HTMLVideoElement | null>;
  /** The game is still being processed, so tracking may simply not exist yet. */
  analyzing: boolean;
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [showBoxes, setShowBoxes] = useState(true);
  const [showIds, setShowIds] = useState(true);
  const [showReferees, setShowReferees] = useState(false);
  const overlay = useOverlay(overlayUrl);
  const ready = overlay?.status === "ready" ? overlay.overlay : null;

  useOverlayCanvas(videoRef, canvasRef, ready, {
    boxes: showBoxes,
    ids: showIds,
    referees: showReferees,
  });

  return (
    <div className="flex flex-col gap-3">
      <div className="relative overflow-hidden rounded-xl bg-black">
        <video
          ref={videoRef}
          src={src}
          controls
          playsInline
          preload="metadata"
          className="aspect-video w-full object-contain"
        >
          Your browser can&apos;t play this video.
        </video>
        {/* Clicks pass through to the video and its controls. */}
        <canvas
          ref={canvasRef}
          aria-hidden="true"
          className="pointer-events-none absolute inset-0 size-full"
        />
      </div>

      {overlay === null && (
        <p className="text-sm text-muted-foreground">
          {analyzing
            ? "Player tracking will show on the video once the analysis finishes."
            : "There's no player tracking for this game yet."}
        </p>
      )}
      {overlay?.status === "loading" && (
        <p className="flex items-center gap-2 text-sm text-muted-foreground" role="status">
          <Loader2 className="size-4 shrink-0 animate-spin" aria-hidden="true" />
          <span className="tabular-nums">
            Loading player tracking{overlay.bytes > 0 && ` (${formatBytes(overlay.bytes)})`}…
          </span>
        </p>
      )}
      {overlay?.status === "error" && (
        <p className="text-sm text-muted-foreground" role="status">
          We couldn&apos;t load the player tracking for this game, so the video is playing without
          it. Reloading the page may help.
        </p>
      )}
      {ready && (
        <div className="flex flex-col gap-2">
          <fieldset className="flex flex-wrap items-center gap-x-5 gap-y-2">
            <legend className="sr-only">Tracking overlay</legend>
            <Toggle checked={showBoxes} onChange={setShowBoxes}>
              Show boxes
            </Toggle>
            <Toggle checked={showIds} onChange={setShowIds} disabled={!showBoxes}>
              Show IDs
            </Toggle>
            {/* Also covers people the tracker couldn't classify as player or referee. */}
            <Toggle checked={showReferees} onChange={setShowReferees} disabled={!showBoxes}>
              Show referees &amp; others
            </Toggle>
          </fieldset>
          <p className="text-sm text-muted-foreground">
            Solid boxes are where the tracker saw someone. Dashed boxes are its best guess
            between sightings. IDs follow one person through the clip; they aren&apos;t jersey
            numbers.
          </p>
        </div>
      )}
    </div>
  );
}
