"use client";

import { useMutation } from "@tanstack/react-query";
import { Loader2, Maximize, Minimize } from "lucide-react";
import {
  useEffect,
  useRef,
  useState,
  type MouseEvent,
  type ReactNode,
  type RefObject,
} from "react";

import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { errorMessage } from "@/lib/api";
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
import { cn } from "@/lib/utils";
import { shouldRenewLink } from "@/lib/video-link";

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
  // The time of the frame on screen, where the browser reports it. On a paused video,
  // video.currentTime can be nearer to the next frame, and boxes would be drawn for that one.
  const frameTime = useRef<number | null>(null);

  useEffect(() => {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    const context = canvas?.getContext("2d");
    if (!video || !canvas || !context) return;

    const draw = () => {
      if (!overlay) return; // frameTime is kept all the same, for when the boxes arrive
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
      const time = frameTime.current ?? video.currentTime;
      const frame = findFrame(overlay.t, time, overlay.frameInterval);
      if (!picture || frame < 0) return;
      context.setTransform(ratio, 0, 0, ratio, 0, 0);
      drawBoxes(context, overlay, frameBoxes(overlay, frame, showReferees), picture, showIds);
    };
    // Until the frame it moves to is reported, currentTime is the best guess.
    const forgetFrame = () => {
      frameTime.current = null;
    };

    // Frame-accurate where supported: the callback carries the presented frame's time.
    let stopLoop: () => void;
    if (typeof video.requestVideoFrameCallback === "function") {
      let handle = 0;
      const onFrame = (_now: number, metadata: VideoFrameCallbackMetadata) => {
        frameTime.current = metadata.mediaTime;
        draw();
        handle = video.requestVideoFrameCallback(onFrame);
      };
      handle = video.requestVideoFrameCallback(onFrame);
      stopLoop = () => video.cancelVideoFrameCallback(handle);
    } else {
      let handle = 0;
      const tick = () => {
        draw();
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

    // "emptied" comes when a new link replaces the old one, and the picture goes.
    const events = ["seeked", "pause", "loadedmetadata", "emptied"] as const;
    for (const name of events) video.addEventListener(name, draw);
    video.addEventListener("seeking", forgetFrame);
    const resize = new ResizeObserver(draw);
    resize.observe(video);
    draw();

    return () => {
      stopLoop();
      for (const name of events) video.removeEventListener(name, draw);
      video.removeEventListener("seeking", forgetFrame);
      resize.disconnect();
      context.setTransform(1, 0, 0, 1, 0, 0);
      context.clearRect(0, 0, canvas.width, canvas.height);
    };
  }, [videoRef, canvasRef, overlay, showBoxes, showIds, showReferees]);
}

/**
 * Keeps the video going past the life of its link: when the link stops working, gets a new one and
 * carries on from the same moment.
 */
function useVideoLink(
  videoRef: RefObject<HTMLVideoElement | null>,
  renewSrc: () => Promise<string | null>,
) {
  // When the video got its current link, and when that link first gave us the video.
  const givenAt = useRef(0);
  const loadedAt = useRef<number | null>(null);
  // Whether the coach wants it playing. video.paused can't say: browsers pause a video that fails.
  const playing = useRef(false);
  const resumeAt = useRef<{ time: number; speed: number } | null>(null);
  const [broken, setBroken] = useState(false);

  const renewal = useMutation({
    mutationFn: renewSrc,
    onSuccess: (src) => {
      const video = videoRef.current;
      if (!video) return;
      if (!src) {
        setBroken(true);
        return;
      }
      // A link that never loaded leaves the video at 0, so keep the moment from before it.
      resumeAt.current ??= { time: video.currentTime, speed: video.playbackRate };
      // Not through a prop: a public link comes back unchanged, and React would skip it.
      video.src = src;
    },
  });

  return {
    // With the new link here, there is still no picture until onSeeked.
    renewing: renewal.isPending || (renewal.isSuccess && !broken),
    problem: renewal.isError
      ? errorMessage(renewal.error)
      : broken
        ? "Check your internet connection and reload the video. If it still won't play, the file may be damaged or in a format this browser can't show."
        : null,
    reload: () => {
      setBroken(false);
      renewal.mutate();
    },
    onPlay: () => {
      playing.current = true;
    },
    onPause: () => {
      if (!videoRef.current?.error) playing.current = false;
    },
    onLoadStart: () => {
      givenAt.current = Date.now();
      loadedAt.current = null;
    },
    onLoadedMetadata: () => {
      const video = videoRef.current;
      if (!video) return;
      loadedAt.current = Date.now();
      if (!resumeAt.current) return;
      video.currentTime = resumeAt.current.time;
      video.playbackRate = resumeAt.current.speed;
      resumeAt.current = null;
      if (playing.current) video.play().catch(() => {}); // the coach can still press play
    },
    onSeeked: () => {
      if (renewal.isSuccess) renewal.reset();
    },
    onError: () => {
      const error = videoRef.current?.error;
      console.warn("Game video failed:", error?.code, error?.message);
      if (shouldRenewLink(givenAt.current, loadedAt.current, Date.now())) renewal.mutate();
      else setBroken(true);
    },
  };
}

/** Safari on iPhones, which only lets a bare video go full screen. */
type IPhoneVideo = HTMLVideoElement & { webkitEnterFullscreen?: () => void };

/** Full screen for the player together with its boxes, where the browser allows that. */
function useFullscreen(
  playerRef: RefObject<HTMLElement | null>,
  videoRef: RefObject<HTMLVideoElement | null>,
) {
  const [active, setActive] = useState(false);

  useEffect(() => {
    const update = () => setActive(document.fullscreenElement === playerRef.current);
    document.addEventListener("fullscreenchange", update);
    return () => document.removeEventListener("fullscreenchange", update);
  }, [playerRef]);

  const toggle = () => {
    if (active) document.exitFullscreen();
    else if (playerRef.current?.requestFullscreen) playerRef.current.requestFullscreen();
    else (videoRef.current as IPhoneVideo | null)?.webkitEnterFullscreen?.();
  };

  return { active, toggle };
}

/**
 * Plays or pauses when the picture is clicked. Chrome and Edge do that by themselves, but not once
 * controlsList has taken their full-screen button away. Other browsers don't have controlsList.
 */
function playOrPause({ currentTarget: video }: MouseEvent<HTMLVideoElement>) {
  if (!("controlsList" in video)) return;
  if (video.paused) video.play().catch(() => {}); // the coach can still press play
  else video.pause();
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
  renewSrc,
  overlayUrl,
  videoRef,
  analyzing,
}: {
  src: string;
  /** Gets a new link for the same video when `src` stops working. */
  renewSrc: () => Promise<string | null>;
  overlayUrl: string | null;
  videoRef: RefObject<HTMLVideoElement | null>;
  /** The game is still being processed, so tracking may simply not exist yet. */
  analyzing: boolean;
}) {
  const playerRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [showBoxes, setShowBoxes] = useState(true);
  const [showIds, setShowIds] = useState(true);
  const [showReferees, setShowReferees] = useState(false);
  const overlay = useOverlay(overlayUrl);
  const ready = overlay?.status === "ready" ? overlay.overlay : null;
  const link = useVideoLink(videoRef, renewSrc);
  const fullscreen = useFullscreen(playerRef, videoRef);

  useOverlayCanvas(videoRef, canvasRef, ready, {
    boxes: showBoxes,
    ids: showIds,
    referees: showReferees,
  });

  return (
    <div
      ref={playerRef}
      className={cn("flex flex-col gap-3", fullscreen.active && "dark bg-background text-foreground")}
    >
      <div
        className={cn(
          "relative overflow-hidden bg-black",
          fullscreen.active ? "min-h-0 flex-1" : "rounded-xl",
        )}
      >
        <video
          ref={videoRef}
          src={src}
          controls
          // The browser's own full screen leaves the boxes behind, so ours replaces it.
          controlsList="nofullscreen"
          playsInline
          preload="metadata"
          className={cn(
            "w-full object-contain [&::-webkit-media-controls-fullscreen-button]:hidden",
            fullscreen.active ? "h-full" : "aspect-video",
          )}
          onClick={playOrPause}
          onPlay={link.onPlay}
          onPause={link.onPause}
          onLoadStart={link.onLoadStart}
          onLoadedMetadata={link.onLoadedMetadata}
          onSeeked={link.onSeeked}
          onError={link.onError}
        >
          Your browser can&apos;t play this video.
        </video>
        {/* Clicks pass through to the video and its controls. */}
        <canvas
          ref={canvasRef}
          aria-hidden="true"
          className="pointer-events-none absolute inset-0 size-full"
        />
        {link.renewing && (
          <p
            role="status"
            className="pointer-events-none absolute top-3 left-1/2 -translate-x-1/2 rounded-full bg-black/70 px-3 py-1 text-sm whitespace-nowrap text-white"
          >
            Reconnecting to the video…
          </p>
        )}
      </div>

      {link.problem && (
        <div className={cn("flex flex-col gap-3", fullscreen.active && "px-4")}>
          <Alert variant="destructive">
            <AlertTitle>We can&apos;t play this video</AlertTitle>
            <AlertDescription>{link.problem}</AlertDescription>
          </Alert>
          <Button className="self-start" onClick={link.reload}>
            Reload video
          </Button>
        </div>
      )}

      <div
        className={cn(
          "flex flex-wrap items-center justify-between gap-x-5 gap-y-3",
          fullscreen.active && "px-4 pb-3",
        )}
      >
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
            We couldn&apos;t load the player tracking for this game, so the video is playing
            without it. Reloading the page may help.
          </p>
        )}
        {ready && (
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
        )}
        <Button variant="outline" onClick={fullscreen.toggle}>
          {fullscreen.active ? <Minimize aria-hidden="true" /> : <Maximize aria-hidden="true" />}
          {fullscreen.active ? "Exit full screen" : "Full screen"}
        </Button>
      </div>
      {ready && !fullscreen.active && (
        <p className="text-sm text-muted-foreground">
          Solid boxes are where the tracker saw someone. Dashed boxes are its best guess between
          sightings. IDs follow one person through the clip; they aren&apos;t jersey numbers.
        </p>
      )}
    </div>
  );
}
